package keepcache

import (
	"bytes"
	"context"
	"encoding/gob"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testShards = 4

// newTestSharded returns a sharded cache whose shards share one fake clock and
// whose evictions are recorded.
func newTestSharded(t *testing.T, cfg Config[string, int]) (*ShardedCache[string, int], *fakeClock, *[]evicted) {
	t.Helper()
	var mu sync.Mutex
	var got []evicted
	cfg.OnEvict = func(k string, v int, r EvictReason) {
		mu.Lock()
		defer mu.Unlock()
		got = append(got, evicted{k, v, r})
	}
	s, err := NewSharded(cfg, testShards)
	if err != nil {
		t.Fatal(err)
	}
	clock := &fakeClock{t: time.Unix(1000, 0)}
	for _, sh := range s.shards {
		sh.now = clock.Now
	}
	return s, clock, &got
}

func TestShardedInvalidShards(t *testing.T) {
	for _, n := range []int{0, -1} {
		if _, err := NewSharded(Config[string, int]{}, n); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("n=%d: err = %v, want ErrInvalidConfig", n, err)
		}
	}
	if _, err := NewSharded(Config[string, int]{TTL: -1}, 2); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("negative TTL: err = %v, want ErrInvalidConfig", err)
	}
}

func TestShardedBasicOps(t *testing.T) {
	s, _, _ := newTestSharded(t, Config[string, int]{})
	const keys = 100
	for i := range keys {
		s.Set(fmt.Sprint(i), i)
	}
	if s.Len() != keys {
		t.Fatalf("Len = %d, want %d", s.Len(), keys)
	}
	used := 0
	for _, sh := range s.shards {
		if sh.Len() > 0 {
			used++
		}
	}
	if used < 2 {
		t.Errorf("keys landed in %d shard(s), want several", used)
	}
	for i := range keys {
		if v, ok := s.Get(fmt.Sprint(i)); !ok || v != i {
			t.Fatalf("Get(%d) = %d, %v", i, v, ok)
		}
	}
	if _, ok := s.Get("missing"); ok {
		t.Error("Get(missing) hit")
	}
	if _, exp, ok := s.GetWithExpiration("1"); !ok || exp.IsZero() {
		t.Errorf("GetWithExpiration = %v, %v", exp, ok)
	}
	s.Delete("1")
	if _, ok := s.Get("1"); ok {
		t.Error("Get after Delete hit")
	}
	st := s.Stats()
	if st.Hits != keys+1 || st.Misses != 2 || st.Items != keys-1 || st.Evictions != 1 {
		t.Errorf("Stats = %+v", st)
	}
}

func TestShardedTTLAndRefresh(t *testing.T) {
	s, clock, got := newTestSharded(t, Config[string, int]{TTL: time.Minute})
	for i := range 20 {
		s.Set(fmt.Sprint(i), i)
	}
	s.SetWithTTL("long", 1, time.Hour)
	clock.Advance(40 * time.Second)
	if _, ok := s.GetAndRefresh("0"); !ok {
		t.Fatal("GetAndRefresh missed")
	}
	clock.Advance(30 * time.Second)
	s.DeleteExpired()
	if s.Len() != 2 {
		t.Fatalf("Len = %d, want 2 (refreshed + long)", s.Len())
	}
	if len(*got) != 19 {
		t.Errorf("evictions = %d, want 19", len(*got))
	}
	for _, ev := range *got {
		if ev.reason != Expired {
			t.Errorf("reason = %v, want Expired", ev.reason)
		}
	}
	if st := s.Stats(); st.Expirations != 19 {
		t.Errorf("Expirations = %d, want 19", st.Expirations)
	}
}

func TestShardedMaxItemsPerShard(t *testing.T) {
	const maxItems = 10 // ceil(10/4) = 3 per shard
	s, _, got := newTestSharded(t, Config[string, int]{MaxItems: maxItems})
	for i := range 200 {
		s.Set(fmt.Sprint(i), i)
	}
	for i, sh := range s.shards {
		if sh.Len() > 3 {
			t.Errorf("shard %d holds %d items, want <= 3", i, sh.Len())
		}
	}
	if s.Len() > testShards*3 {
		t.Errorf("Len = %d", s.Len())
	}
	if len(*got) == 0 {
		t.Error("OnEvict never called for capacity")
	}
	for _, ev := range *got {
		if ev.reason != Capacity {
			t.Fatalf("reason = %v, want Capacity", ev.reason)
		}
	}
}

func TestShardedGetOrLoadDedup(t *testing.T) {
	s, _, _ := newTestSharded(t, Config[string, int]{})
	var calls atomic.Int32
	release := make(chan struct{})
	load := func(context.Context, string) (int, error) {
		calls.Add(1)
		<-release
		return 7, nil
	}
	const workers = 16
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if v, err := s.GetOrLoad(context.Background(), "k", load); err != nil || v != 7 {
				t.Errorf("GetOrLoad = %d, %v", v, err)
			}
		}()
	}
	eventually(t, "a loader is running", func() bool { return calls.Load() > 0 })
	close(release)
	wg.Wait()
	if n := calls.Load(); n != 1 {
		t.Errorf("loader ran %d times, want 1", n)
	}
}

func TestShardedBackupRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "backup.gob")
	plain, err := New(Config[string, int]{TTL: time.Hour, BackupPath: path})
	if err != nil {
		t.Fatal(err)
	}
	const keys = 50
	for i := range keys {
		plain.Set(fmt.Sprint(i), i)
	}
	if err := plain.Save(context.Background()); err != nil {
		t.Fatal(err)
	}

	s, err := NewSharded(Config[string, int]{TTL: time.Hour, BackupPath: path}, testShards)
	if err != nil {
		t.Fatal(err)
	}
	if s.Len() != keys {
		t.Fatalf("sharded Len = %d, want %d", s.Len(), keys)
	}
	for i := range keys {
		if v, ok := s.Get(fmt.Sprint(i)); !ok || v != i {
			t.Fatalf("Get(%d) = %d, %v", i, v, ok)
		}
	}
	s.Set("extra", -1)
	if err := s.Save(context.Background()); err != nil {
		t.Fatal(err)
	}

	back, err := New(Config[string, int]{TTL: time.Hour, BackupPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if back.Len() != keys+1 {
		t.Fatalf("plain Len = %d, want %d", back.Len(), keys+1)
	}
	if v, ok := back.Get("extra"); !ok || v != -1 {
		t.Errorf("Get(extra) = %d, %v", v, ok)
	}
}

func TestShardedSaveWithoutPath(t *testing.T) {
	s, _, _ := newTestSharded(t, Config[string, int]{})
	if err := s.Save(context.Background()); err != nil {
		t.Errorf("Save = %v, want nil", err)
	}
}

func TestShardedSaveCancelledContext(t *testing.T) {
	s, err := NewSharded(Config[string, int]{BackupPath: filepath.Join(t.TempDir(), "b")}, 2)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := s.Save(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("Save = %v, want context.Canceled", err)
	}
}

func TestShardedCorruptBackup(t *testing.T) {
	path := filepath.Join(t.TempDir(), "backup.gob")
	writeBackupFile(t, path, []byte("garbage"), 0o600)
	if _, err := NewSharded(Config[string, int]{BackupPath: path}, testShards); !errors.Is(err, ErrCorruptBackup) {
		t.Errorf("err = %v, want ErrCorruptBackup", err)
	}
}

// An unhashable dynamic key makes the shard hash panic; NewSharded must turn
// that into ErrCorruptBackup instead of crashing.
func TestShardedUnhashableKeyBackup(t *testing.T) {
	gob.Register([]int(nil))
	snap := snapshot[any, int]{Version: snapshotVersion, Items: []snapshotItem[any, int]{
		{Key: []int{1}, Value: 1, ExpiresAt: time.Now().Add(time.Hour), TTL: time.Hour},
	}}
	var buf bytes.Buffer
	if err := encodeSnapshot(&buf, snap); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "backup.gob")
	writeBackupFile(t, path, buf.Bytes(), 0o600)
	if _, err := NewSharded(Config[any, int]{BackupPath: path}, testShards); !errors.Is(err, ErrCorruptBackup) {
		t.Errorf("err = %v, want ErrCorruptBackup", err)
	}
}

func TestShardedInsecureBackup(t *testing.T) {
	path := filepath.Join(t.TempDir(), "backup.gob")
	writeBackupFile(t, path, validSnapshotBytes(t), 0o666)
	if _, err := NewSharded(Config[string, int]{BackupPath: path}, testShards); !errors.Is(err, ErrInsecureBackup) {
		t.Errorf("err = %v, want ErrInsecureBackup", err)
	}
}

func TestShardedRunFinalSave(t *testing.T) {
	path := filepath.Join(t.TempDir(), "backup.gob")
	s, err := NewSharded(Config[string, int]{TTL: time.Hour, BackupPath: path}, testShards)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 20 {
		s.Set(fmt.Sprint(i), i)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Run = %v", err)
	}
	back, err := New(Config[string, int]{TTL: time.Hour, BackupPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if back.Len() != 20 {
		t.Errorf("backup holds %d items, want 20", back.Len())
	}
}

func TestShardedRunCleanup(t *testing.T) {
	s, clock, _ := newTestSharded(t, Config[string, int]{TTL: time.Minute, CleanupInterval: time.Millisecond})
	for i := range 10 {
		s.Set(fmt.Sprint(i), i)
	}
	clock.Advance(time.Hour)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	eventually(t, "cleanup sweep", func() bool { return s.Len() == 0 })
	cancel()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}
