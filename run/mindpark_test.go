package run

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
)

func fakeSlotCall(dir string, actions *[]string) func(url, action, file string, slot int) (int, error) {
	return func(url, action, file string, slot int) (int, error) {
		if actions != nil {
			*actions = append(*actions, action+":"+file)
		}
		p := filepath.Join(dir, file)
		if action == "save" {
			if err := os.WriteFile(p, make([]byte, 2048), 0o600); err != nil {
				return 0, err
			}
			return 12000, nil
		}
		if _, err := os.Stat(p); err != nil {
			return 0, err
		}
		return 12000, nil
	}
}

func TestMindParkFlipFlopAndLRUEviction(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "main",
		Path:  "/models/test.gguf",
		Port:  40553,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 1, KVType: "q4_0", CtxPerSlot: 32768}},
	}
	pk := newMindPark(m, dir, 4096) // tiny 4 KiB cap to exercise LRU eviction

	var actions []string
	pk.slotCall = fakeSlotCall(dir, &actions)

	// 1. First call for focus-a on empty slot 0 -> cold.
	sl, st, rel := pk.prepare(context.Background(), "calyx:rocky:focus-a", "", -1, 2, nil, "main")
	if sl != 0 || st != "cold" {
		t.Fatalf("step 1: got slot=%d state=%q", sl, st)
	}
	rel()

	// 2. Second call for focus-a -> VRAM hit (0ms, no save/restore).
	sl, st, rel = pk.prepare(context.Background(), "calyx:rocky:focus-a", "", -1, 2, nil, "main")
	if sl != 0 || st != "vram_hit" {
		t.Fatalf("step 2: got slot=%d state=%q", sl, st)
	}
	rel()

	// 3. Executive thread interrupts on busy 1-slot card -> parks focus-a, starts exec cold.
	sl, st, rel = pk.prepare(context.Background(), "calyx:rocky:exec", "", -1, 2, nil, "main")
	if sl != 0 || st != "cold" {
		t.Fatalf("step 3: got slot=%d state=%q", sl, st)
	}
	rel()

	// 4. Focus-a resumes -> parks exec, restores focus-a!
	sl, st, rel = pk.prepare(context.Background(), "calyx:rocky:focus-a", "", -1, 2, nil, "main")
	if sl != 0 || st != "park_swapped" {
		t.Fatalf("step 4: got slot=%d state=%q", sl, st)
	}
	rel()

	// 5. Two more distinct focuses -> LRU cap (4 KiB = 2 entries) evicts oldest snapshot.
	_, _, rel = pk.prepare(context.Background(), "calyx:rocky:focus-b", "", -1, 2, nil, "main")
	rel()
	_, _, rel = pk.prepare(context.Background(), "calyx:rocky:focus-c", "", -1, 2, nil, "main")
	rel()

	pk.mu.Lock()
	parkCount := len(pk.parked)
	pk.mu.Unlock()
	if parkCount > 2 {
		t.Fatalf("expected LRU eviction to cap parked entries at 2, got %d", parkCount)
	}
}

func TestMindParkPersistsAcrossRestartAndInvalidatesOnModelChange(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "bees",
		Path:  "/models/fast.gguf",
		Port:  40554,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 2, KVType: "q4_0", CtxPerSlot: 65536}},
	}
	pk := newMindPark(m, dir, 64<<10)
	pk.slotCall = fakeSlotCall(dir, nil)

	// Populate slot 0 (keeper) and slot 1 (worker), then save immutable seed on slot 1.
	sl0, st0, rel0 := pk.prepare(context.Background(), "keeper:rocky", "", -1, 0, nil, "bees")
	if sl0 != 0 || st0 != "cold" {
		t.Fatalf("keeper slot=%d state=%q", sl0, st0)
	}
	rel0()

	sl1, _, rel1 := pk.prepare(context.Background(), "seed:websearch:conversation", "", -1, 2, nil, "bees")
	if _, err := pk.saveSeed("seed:websearch:conversation", sl1, nil, "bees"); err != nil {
		t.Fatalf("saveSeed: %v", err)
	}
	rel1()

	// Evict slot 1 with another worker so keeper:rocky stays pinned on slot 0 while
	// worker-a takes slot 1 (never overwriting the immutable seed!).
	slW, stW, relW := pk.prepare(context.Background(), "worker:a", "", -1, 2, nil, "bees")
	if slW != 1 || stW != "cold" {
		t.Fatalf("worker-a slot=%d state=%q, want slot 1 cold (keeper slot 0 protected)", slW, stW)
	}
	relW()

	// Now displace slot 1 with worker:b -> parks worker:a to disk!
	slW2, _, relW2 := pk.prepare(context.Background(), "worker:b", "", -1, 2, nil, "bees")
	if slW2 != 1 {
		t.Fatalf("worker-b slot=%d, want 1 (keeper slot 0 must remain protected)", slW2)
	}
	relW2()

	// Simulate restart with identical model + kvType + slots: park-index.json MUST keep
	// both the immutable seed AND worker:a's parked snapshot!
	pk2 := newMindPark(m, dir, 64<<10)
	pk2.slotCall = fakeSlotCall(dir, nil)
	pk2.mu.Lock()
	hasSeed := pk2.parked["seed:websearch:conversation"] != nil && pk2.parked["seed:websearch:conversation"].Seed
	hasWorkerA := pk2.parked["worker:a"] != nil
	pk2.mu.Unlock()
	if !hasSeed || !hasWorkerA {
		t.Fatalf("after restart: hasSeed=%v hasWorkerA=%v, want both true", hasSeed, hasWorkerA)
	}

	// Simulate restart with a DIFFERENT model file: incompatible snapshots MUST be cleaned!
	mOther := m
	mOther.Path = "/models/other.gguf"
	pk3 := newMindPark(mOther, dir, 64<<10)
	pk3.mu.Lock()
	n3 := len(pk3.parked)
	pk3.mu.Unlock()
	if n3 != 0 {
		t.Fatalf("after model change: parked count=%d, want 0", n3)
	}
	if matches, _ := filepath.Glob(filepath.Join(dir, "*.bin")); len(matches) != 0 {
		t.Fatalf("incompatible .bin files were not cleaned: %v", matches)
	}
}

func TestMindParkSeedForkOnRestoreAndPreload(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "bees",
		Path:  "/models/fast.gguf",
		Port:  40555,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 2, KVType: "q4_0", CtxPerSlot: 65536}},
	}
	pk := newMindPark(m, dir, 4096) // cap = 2 files (2 KiB each)
	var actions []string
	pk.slotCall = fakeSlotCall(dir, &actions)

	// Save immutable seed on slot 0.
	sl, _, rel := pk.prepare(context.Background(), "seed:websearch", "", -1, 2, nil, "bees")
	if _, err := pk.saveSeed("seed:websearch", sl, nil, "bees"); err != nil {
		t.Fatalf("saveSeed: %v", err)
	}
	beforeDup := len(actions)
	if _, err := pk.saveSeed("seed:websearch", sl, nil, "bees"); err != nil {
		t.Fatalf("duplicate saveSeed: %v", err)
	}
	if len(actions) != beforeDup {
		t.Fatalf("duplicate saveSeed rewrote existing seed on disk: actions=%v", actions)
	}
	rel()

	// Preload an unknown key with no seed -> cold without evicting slot 0!
	resCold := pk.preload(context.Background(), "unknown-key", "", 2, nil, "bees")
	if resCold.State != "cold" || resCold.Slot != -1 {
		t.Fatalf("preload unknown = %+v, want cold/-1", resCold)
	}

	// Flight 1 forks from seed:websearch into slot 1 -> seed_forked, seed remains intact!
	slF1, stF1, relF1 := pk.prepare(context.Background(), "flight:1", "seed:websearch", -1, 2, nil, "bees")
	if slF1 != 1 || stF1 != "seed_forked" {
		t.Fatalf("flight 1 = slot %d state %q, want 1 seed_forked", slF1, stF1)
	}
	relF1()

	// Flight 2 also forks from seed:websearch -> still seed_forked, seed untouched!
	slF2, stF2, relF2 := pk.prepare(context.Background(), "flight:2", "seed:websearch", -1, 2, nil, "bees")
	if stF2 != "seed_forked" {
		t.Fatalf("flight 2 = slot %d state %q, want seed_forked", slF2, stF2)
	}
	relF2()

	// Even under LRU pressure (4 KiB cap = 2 files), normal parked flights evict before the immutable seed!
	_, _, relF3 := pk.prepare(context.Background(), "flight:3", "", -1, 2, nil, "bees")
	relF3()
	_, _, relF4 := pk.prepare(context.Background(), "flight:4", "", -1, 2, nil, "bees")
	relF4()

	pk.mu.Lock()
	seedStillThere := pk.parked["seed:websearch"] != nil && pk.parked["seed:websearch"].Seed
	pk.mu.Unlock()
	if !seedStillThere {
		t.Fatalf("immutable seed was evicted ahead of mutable parked entries")
	}

	// Zero-inference preload for a parked flight restores into VRAM cleanly!
	resPre := pk.preload(context.Background(), "flight:5", "seed:websearch", 0, nil, "bees")
	if resPre.State != "seed_forked" || resPre.Slot < 0 {
		t.Fatalf("preload from seed = %+v, want seed_forked", resPre)
	}
	// Second preload hits VRAM directly in 0ms!
	resHit := pk.preload(context.Background(), "flight:5", "seed:websearch", 0, nil, "bees")
	if resHit.State != "vram_hit" || resHit.Slot != resPre.Slot {
		t.Fatalf("second preload = %+v, want vram_hit on slot %d", resHit, resPre.Slot)
	}
}

func TestMindParkSkipsSmallContextBeforeDiskSave(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "molerat-0",
		Path:  "/models/baby-molerat.gguf",
		Port:  40556,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 1, KVType: "q4_0", CtxPerSlot: 94208}},
	}
	pk := newMindPark(m, dir, 64<<20)

	var actions []string
	curTokens := 1702
	pk.slotTokens = func(string, int) (int, bool) { return curTokens, true }
	pk.slotCall = func(url, action, file string, slot int) (int, error) {
		actions = append(actions, action+":"+file)
		if action == "save" {
			if err := os.WriteFile(filepath.Join(dir, file), make([]byte, 1024), 0o600); err != nil {
				return 0, err
			}
			return curTokens, nil
		}
		return curTokens, nil
	}

	// 1. Seed slot 0 with session-a (1702 tokens < minParkTokens=4096).
	sl, st, rel := pk.prepare(context.Background(), "session-a", "", -1, 1, nil, "molerat-0")
	if sl != 0 || st != "cold" {
		t.Fatalf("session-a: slot=%d state=%q", sl, st)
	}
	rel()

	// 2. Displacing with session-b MUST NOT call action=save (0 disk I/O)!
	sl, st, rel = pk.prepare(context.Background(), "session-b", "", -1, 1, nil, "molerat-0")
	if sl != 0 || st != "cold" {
		t.Fatalf("session-b: slot=%d state=%q", sl, st)
	}
	rel()
	if len(actions) != 0 {
		t.Fatalf("expected 0 save calls for 1702-token slot (< %d), got %v", minParkTokens, actions)
	}

	// 3. parkIdleSlots must also skip small contexts without calling action=save.
	parked, _ := pk.parkIdleSlots(false, nil, "molerat-0")
	if parked != 0 || len(actions) != 0 {
		t.Fatalf("parkIdleSlots should skip < %d tokens, got parked=%d actions=%v", minParkTokens, parked, actions)
	}

	// 4. Explicit immutable saveSeed still honors minSeedTokens (512) for 1702-token Band-1 seeds.
	if n, err := pk.saveSeed("seed:band1", 0, nil, "molerat-0"); err != nil || n != 1702 {
		t.Fatalf("saveSeed(1702) = (%d, %v), want (1702, nil)", n, err)
	}
	if len(actions) != 1 {
		t.Fatalf("expected 1 save call for immutable seed, got %v", actions)
	}

	// 5. Once a session grows >= minParkTokens (8192), displacing it DOES park to disk.
	curTokens = 8192
	sl, _, rel = pk.prepare(context.Background(), "session-c", "", -1, 1, nil, "molerat-0")
	rel()
	if sl != 0 || len(actions) != 2 {
		t.Fatalf("expected 8192-token session-b to be parked on displacement, got slot=%d actions=%v", sl, actions)
	}
}
