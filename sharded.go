package keepcache

import (
	"context"
	"fmt"
	"hash/maphash"
	"sync"
	"time"
)

// ShardedCache spreads keys over n independent Cache shards to cut lock
// contention under heavy parallel writes. Build it with NewSharded.
//
// Limits are per shard: MaxItems is split across shards and the soonest-expiring
// item is evicted within the shard of the new key, so the overall limit and
// eviction order are approximate. Save snapshots the shards one after another,
// not at one instant. OnEvict and Logger are shared by all shards. The backup
// uses the same format as Cache, so a file written by one can be loaded by the
// other.
type ShardedCache[K comparable, V any] struct {
	shards []*Cache[K, V]
	seed   maphash.Seed
	cfg    Config[K, V]

	// saveMu serializes Save so snapshots reach disk in the order taken.
	saveMu sync.Mutex
}

// NewSharded returns a ShardedCache of n shards. n < 1 or an invalid cfg yield
// an error wrapping ErrInvalidConfig. MaxItems applies per shard as
// ceil(MaxItems/n). When BackupPath is set, NewSharded loads it once and
// distributes the items by key; see Config.BackupPath for ErrCorruptBackup and
// ErrInsecureBackup. Run, Save and the other methods behave as on Cache, with
// the per-shard caveats described on ShardedCache.
func NewSharded[K comparable, V any](cfg Config[K, V], n int) (*ShardedCache[K, V], error) {
	if n < 1 {
		return nil, fmt.Errorf("shard count %d is below 1: %w", n, ErrInvalidConfig)
	}
	shardCfg := cfg
	shardCfg.BackupPath = ""
	if cfg.MaxItems > 0 {
		shardCfg.MaxItems = (cfg.MaxItems + n - 1) / n
	}
	s := &ShardedCache[K, V]{shards: make([]*Cache[K, V], n), seed: maphash.MakeSeed()}
	for i := range s.shards {
		shard, err := New(shardCfg)
		if err != nil {
			return nil, err
		}
		s.shards[i] = shard
	}
	s.cfg = s.shards[0].cfg
	s.cfg.BackupPath = cfg.BackupPath
	if cfg.BackupPath != "" {
		if err := s.load(); err != nil {
			return nil, fmt.Errorf("load backup %q: %w", cfg.BackupPath, err)
		}
	}
	return s, nil
}

func (s *ShardedCache[K, V]) shard(key K) *Cache[K, V] {
	return s.shards[s.index(key)]
}

func (s *ShardedCache[K, V]) index(key K) uint64 {
	return maphash.Comparable(s.seed, key) % uint64(len(s.shards))
}

// Run sweeps expired items from every shard each CleanupInterval and, when
// BackupPath is set, saves a backup every BackupInterval. It blocks until ctx
// is done, then performs a final Save with its own bounded context and returns
// that error. Periodic Save errors are logged and do not stop Run.
func (s *ShardedCache[K, V]) Run(ctx context.Context) error {
	cleanup := time.NewTicker(s.cfg.CleanupInterval)
	defer cleanup.Stop()
	var backup <-chan time.Time
	if s.cfg.BackupPath != "" {
		t := time.NewTicker(s.cfg.BackupInterval)
		defer t.Stop()
		backup = t.C
	}
	for {
		select {
		case <-ctx.Done():
			return s.saveOnShutdown()
		case <-cleanup.C:
			s.DeleteExpired()
		case <-backup:
			if err := s.Save(ctx); err != nil {
				s.cfg.Logger.Warn("periodic backup failed", "path", s.cfg.BackupPath, "error", err)
			}
		}
	}
}

// saveOnShutdown uses a fresh context because the caller's is already done.
func (s *ShardedCache[K, V]) saveOnShutdown() error {
	ctx, cancel := context.WithTimeout(context.Background(), finalSaveTimeout)
	defer cancel()
	if err := s.Save(ctx); err != nil {
		return fmt.Errorf("final backup: %w", err)
	}
	return nil
}

// Set is Cache.Set on the key's shard.
func (s *ShardedCache[K, V]) Set(key K, value V) { s.shard(key).Set(key, value) }

// SetWithTTL is Cache.SetWithTTL on the key's shard.
func (s *ShardedCache[K, V]) SetWithTTL(key K, value V, ttl time.Duration) {
	s.shard(key).SetWithTTL(key, value, ttl)
}

// Get is Cache.Get on the key's shard.
func (s *ShardedCache[K, V]) Get(key K) (V, bool) { return s.shard(key).Get(key) }

// GetWithExpiration is Cache.GetWithExpiration on the key's shard.
func (s *ShardedCache[K, V]) GetWithExpiration(key K) (V, time.Time, bool) {
	return s.shard(key).GetWithExpiration(key)
}

// GetAndRefresh is Cache.GetAndRefresh on the key's shard.
func (s *ShardedCache[K, V]) GetAndRefresh(key K) (V, bool) { return s.shard(key).GetAndRefresh(key) }

// GetOrLoad is Cache.GetOrLoad on the key's shard; concurrent loads of one key
// share a single call because a key always maps to the same shard.
func (s *ShardedCache[K, V]) GetOrLoad(ctx context.Context, key K, load func(ctx context.Context, key K) (V, error)) (V, error) {
	return s.shard(key).GetOrLoad(ctx, key, load)
}

// Delete is Cache.Delete on the key's shard.
func (s *ShardedCache[K, V]) Delete(key K) { s.shard(key).Delete(key) }

// DeleteExpired removes the expired items of every shard.
func (s *ShardedCache[K, V]) DeleteExpired() {
	for _, shard := range s.shards {
		shard.DeleteExpired()
	}
}

// Len returns the number of stored items over all shards, including expired
// ones not yet swept.
func (s *ShardedCache[K, V]) Len() int {
	total := 0
	for _, shard := range s.shards {
		total += shard.Len()
	}
	return total
}

// Stats returns the counters summed over all shards.
func (s *ShardedCache[K, V]) Stats() Stats {
	var total Stats
	for _, shard := range s.shards {
		st := shard.Stats()
		total.Hits += st.Hits
		total.Misses += st.Misses
		total.Evictions += st.Evictions
		total.Expirations += st.Expirations
		total.Items += st.Items
	}
	return total
}

// Save writes the live items of all shards to Config.BackupPath atomically, as
// one file in the Cache format. It is a no-op returning nil when BackupPath is
// empty.
func (s *ShardedCache[K, V]) Save(ctx context.Context) error {
	if s.cfg.BackupPath == "" {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	s.saveMu.Lock()
	defer s.saveMu.Unlock()
	snap := snapshot[K, V]{Version: snapshotVersion}
	for _, shard := range s.shards {
		snap.Items = append(snap.Items, shard.snapshot().Items...)
	}
	return writeSnapshot(s.cfg.BackupPath, snap)
}

// load restores the backup into the shards, each item into the shard its key
// hashes to. A missing file is not an error.
func (s *ShardedCache[K, V]) load() (err error) {
	defer recoverCorrupt(&err)
	snap, err := readBackup[K, V](s.cfg.BackupPath, s.cfg.MaxBackupSize)
	if err != nil {
		return err
	}
	parts := make([]snapshot[K, V], len(s.shards))
	for _, it := range snap.Items {
		i := s.index(it.Key)
		parts[i].Items = append(parts[i].Items, it)
	}
	for i, shard := range s.shards {
		shard.restore(parts[i])
	}
	return nil
}
