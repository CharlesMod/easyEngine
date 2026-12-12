package run

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
)

func TestMindParkFlipFlopAndLRUEviction(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "main",
		Path:  "/models/test.gguf",
		Port:  40553,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 1, KVType: "q4_0"}},
	}
	pk := newMindPark(m, dir, 4096) // tiny 4 KiB cap to exercise LRU eviction

	var actions []string
	pk.slotCall = func(url, action, file string, slot int) (int, error) {
		actions = append(actions, action+":"+file)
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

	// 1. First call for focus-a on empty slot 0 -> cold.
	sl, st, rel := pk.prepare(context.Background(), "calyx:rocky:focus-a", -1, nil, "main")
	if sl != 0 || st != "cold" {
		t.Fatalf("step 1: got slot=%d state=%q", sl, st)
	}
	rel()

	// 2. Second call for focus-a -> VRAM hit (0ms, no save/restore).
	sl, st, rel = pk.prepare(context.Background(), "calyx:rocky:focus-a", -1, nil, "main")
	if sl != 0 || st != "vram_hit" {
		t.Fatalf("step 2: got slot=%d state=%q", sl, st)
	}
	rel()

	// 3. Executive thread interrupts on busy 1-slot card -> parks focus-a, starts exec cold.
	sl, st, rel = pk.prepare(context.Background(), "calyx:rocky:exec", -1, nil, "main")
	if sl != 0 || st != "cold" {
		t.Fatalf("step 3: got slot=%d state=%q", sl, st)
	}
	rel()

	// 4. Focus-a resumes -> parks exec, restores focus-a!
	sl, st, rel = pk.prepare(context.Background(), "calyx:rocky:focus-a", -1, nil, "main")
	if sl != 0 || st != "park_swapped" {
		t.Fatalf("step 4: got slot=%d state=%q", sl, st)
	}
	rel()

	// 5. Two more distinct focuses -> LRU cap (4 KiB = 2 entries) evicts oldest snapshot.
	_, _, rel = pk.prepare(context.Background(), "calyx:rocky:focus-b", -1, nil, "main")
	rel()
	_, _, rel = pk.prepare(context.Background(), "calyx:rocky:focus-c", -1, nil, "main")
	rel()

	pk.mu.Lock()
	parkCount := len(pk.parked)
	pk.mu.Unlock()
	if parkCount > 2 {
		t.Fatalf("expected LRU eviction to cap parked entries at 2, got %d", parkCount)
	}
}
