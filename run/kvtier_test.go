//go:build !windows

package run

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
)

func TestKVTierPathConfinementAndNonSlotSafety(t *testing.T) {
	outer := t.TempDir()
	dir := filepath.Join(outer, "slots")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	outsideFile := filepath.Join(outer, "secret.bin")
	if err := os.WriteFile(outsideFile, []byte("keep-me"), 0o600); err != nil {
		t.Fatal(err)
	}
	noteFile := filepath.Join(dir, "notes.txt")
	if err := os.WriteFile(noteFile, []byte("user-note"), 0o600); err != nil {
		t.Fatal(err)
	}
	idxFile := filepath.Join(dir, "index.json")
	if err := os.WriteFile(idxFile, []byte("[]"), 0o600); err != nil {
		t.Fatal(err)
	}
	symName := "park-0123456789abcdef.bin"
	if err := os.Symlink(outsideFile, filepath.Join(dir, symName)); err != nil {
		t.Fatal(err)
	}

	// Traversal, nested paths, hidden files, non-slot names, and symlinks must all be rejected.
	for _, bad := range []string{
		"../secret.bin",
		"sub/park-0123456789abcdef.bin",
		".park-0123456789abcdef.bin",
		"notes.txt",
		"index.json",
		"park-index.json",
		symName,
	} {
		if _, ok := confineSlotPath(dir, bad); ok {
			t.Errorf("confineSlotPath(%q) = ok, want rejected", bad)
		}
		if _, ok := safeRemoveSlotFile(dir, bad); ok {
			t.Errorf("safeRemoveSlotFile(%q) = ok, want rejected", bad)
		}
	}

	// Valid managed slot files must pass confinement and be removable.
	good := "park-fedcba9876543210.bin"
	if err := os.WriteFile(filepath.Join(dir, good), make([]byte, 512), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, ok := confineSlotPath(dir, good); !ok {
		t.Fatalf("confineSlotPath(%q) rejected valid file", good)
	}
	if freed, ok := safeRemoveSlotFile(dir, good); !ok || freed != 512 {
		t.Fatalf("safeRemoveSlotFile(%q) = (%d, %v), want (512, true)", good, freed, ok)
	}

	// Verify non-slot files, symlink, and outside target remain untouched.
	for _, p := range []string{outsideFile, noteFile, idxFile} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("%s was unexpectedly affected: %v", p, err)
		}
	}
}

func TestKVTierBoundedLRUEvictionBytesAndFileCount(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	makeFile := func(name string, sz int, age time.Duration) {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, make([]byte, sz), 0o600); err != nil {
			t.Fatal(err)
		}
		mt := now.Add(-age)
		if err := os.Chtimes(p, mt, mt); err != nil {
			t.Fatal(err)
		}
	}

	// Non-slot file must survive all eviction sweeps.
	makeFile("notes.txt", 4096, 10*time.Hour)
	// Four managed slot files of 1024 bytes each, oldest to newest.
	makeFile("park-0000000000000001.bin", 1024, 4*time.Hour)
	makeFile("park-0000000000000002.bin", 1024, 3*time.Hour)
	makeFile("slot0-100-1.bin", 1024, 2*time.Hour)
	makeFile("qwen4-slot0.bin", 1024, 1*time.Hour)

	// Cap bytes at 2048 while protecting the oldest file: must evict #2 and slot0-100-1.bin,
	// leaving protected #1 and newest qwen4-slot0.bin (plus notes.txt).
	ev, freed := EnforceSlotCacheDirBudget(dir, 2048, 0, map[string]bool{"park-0000000000000001.bin": true}, nil)
	if ev != 2 || freed != 2048 {
		t.Fatalf("byte-cap eviction = (%d, %d), want (2, 2048)", ev, freed)
	}
	for _, wantGone := range []string{"park-0000000000000002.bin", "slot0-100-1.bin"} {
		if _, err := os.Stat(filepath.Join(dir, wantGone)); !os.IsNotExist(err) {
			t.Errorf("expected %s to be evicted", wantGone)
		}
	}
	for _, wantStay := range []string{"park-0000000000000001.bin", "qwen4-slot0.bin", "notes.txt"} {
		if _, err := os.Stat(filepath.Join(dir, wantStay)); err != nil {
			t.Errorf("expected %s to remain: %v", wantStay, err)
		}
	}

	// Now enforce a strict maxFiles=1 cap with no protection: must evict oldest remaining (#1).
	ev2, freed2 := EnforceSlotCacheDirBudget(dir, 1<<20, 1, nil, nil)
	if ev2 != 1 || freed2 != 1024 {
		t.Fatalf("file-count eviction = (%d, %d), want (1, 1024)", ev2, freed2)
	}
	if _, err := os.Stat(filepath.Join(dir, "park-0000000000000001.bin")); !os.IsNotExist(err) {
		t.Fatalf("expected oldest managed file to be evicted under maxFiles=1")
	}
	if _, err := os.Stat(filepath.Join(dir, "notes.txt")); err != nil {
		t.Fatalf("notes.txt must never be evicted: %v", err)
	}
}

func TestKVTierParkIndexPersistenceRehydrationAndInvalidation(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "coder",
		Path:  "/models/qwen4.gguf",
		Port:  40991,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 1, KVType: "q4_0"}},
	}

	mockSlot := func(url, action, file string, slot int) (int, error) {
		p := filepath.Join(dir, file)
		switch action {
		case "save":
			if err := os.WriteFile(p, make([]byte, 1024), 0o600); err != nil {
				return 0, err
			}
			return 4096, nil
		case "restore":
			if _, err := os.Stat(p); err != nil {
				return 0, err
			}
			return 4096, nil
		case "erase":
			return 0, nil
		}
		return 0, nil
	}

	// Run 1: populate slot 0 with sess-a, then pre-park idle slots before a shrink/yield restart.
	pk1 := newMindParkWith(m, dir, 1<<20, 2)
	pk1.slotCall = mockSlot

	sl, st, rel := pk1.prepare(context.Background(), "sess-a", "", -1, 2, nil, "coder")
	if sl != 0 || st != "cold" {
		t.Fatalf("sess-a cold = (%d, %q)", sl, st)
	}
	rel()
	parked, toks := pk1.parkIdleSlots(true, nil, "coder")
	if parked != 1 || toks != 4096 {
		t.Fatalf("parkIdleSlots = (%d, %d), want (1, 4096)", parked, toks)
	}
	if _, err := os.Stat(filepath.Join(dir, parkIndexFile)); err != nil {
		t.Fatalf("park-index.json missing after pre-park: %v", err)
	}

	// Run 2 (same model + KV type after shrink/yield): fresh mindPark rehydrates park-index.json
	// and transparently restores sess-a on first request!
	pk2 := newMindParkWith(m, dir, 1<<20, 2)
	pk2.slotCall = mockSlot
	sl, st, rel = pk2.prepare(context.Background(), "sess-a", "", -1, 2, nil, "coder")
	if sl != 0 || st != "ram_restored" {
		t.Fatalf("after restart sess-a = (%d, %q), want (0, ram_restored)", sl, st)
	}
	rel()

	// Exercise maxFiles=2 cap in mindPark.evictLocked(): park 3 distinct contexts -> cap at 2.
	for _, k := range []string{"sess-b", "sess-c", "sess-d"} {
		_, _, r := pk2.prepare(context.Background(), k, "", -1, 2, nil, "coder")
		r()
	}
	pk2.mu.Lock()
	gotParked := len(pk2.parked)
	pk2.mu.Unlock()
	if gotParked > 2 {
		t.Fatalf("expected maxFiles=2 cap on parked entries, got %d", gotParked)
	}

	// Run 3 (different KV type): incompatible park-index.json and stale park-*.bin files are purged!
	mChanged := m
	mChanged.Shape.KVType = "q8_0"
	pk3 := newMindParkWith(mChanged, dir, 1<<20, 2)
	pk3.mu.Lock()
	afterChange := len(pk3.parked)
	pk3.mu.Unlock()
	if afterChange != 0 {
		t.Fatalf("expected 0 parked entries after KV type change, got %d", afterChange)
	}
	if matches, _ := filepath.Glob(filepath.Join(dir, "park-*.bin")); len(matches) != 0 {
		t.Fatalf("expected stale park-*.bin files purged on KV change, found %v", matches)
	}
}

func TestKVTierParkIdleSlotsSkipsBusyAndErasesIdle(t *testing.T) {
	dir := t.TempDir()
	m := Mind{
		Name:  "multi",
		Path:  "/models/qwen4.gguf",
		Port:  40992,
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 2, KVType: "q4_0"}},
	}
	pk := newMindParkWith(m, dir, 1<<20, 8)
	var erased []int
	pk.slotCall = func(url, action, file string, slot int) (int, error) {
		switch action {
		case "save":
			_ = os.WriteFile(filepath.Join(dir, file), make([]byte, 512), 0o600)
			return 2048, nil
		case "erase":
			erased = append(erased, slot)
			return 0, nil
		}
		return 2048, nil
	}

	// Slot 0 becomes idle; slot 1 remains busy (in-flight request).
	sl0, _, rel0 := pk.prepare(context.Background(), "idle-ctx", "", -1, 2, nil, "multi")
	rel0()
	sl1, _, rel1 := pk.prepare(context.Background(), "busy-ctx", "", -1, 2, nil, "multi")
	defer rel1()
	if sl0 != 0 || sl1 != 1 {
		t.Fatalf("slots = (%d, %d), want (0, 1)", sl0, sl1)
	}

	parked, _ := pk.parkIdleSlots(true, nil, "multi")
	if parked != 1 {
		t.Fatalf("parked = %d, want 1 (only idle slot)", parked)
	}
	if len(erased) != 1 || erased[0] != 0 {
		t.Fatalf("erased = %v, want [0]", erased)
	}
	pk.mu.Lock()
	if pk.slots[0].key != "" || pk.slots[1].key != "busy-ctx" {
		t.Fatalf("slot keys after erase = (%q, %q)", pk.slots[0].key, pk.slots[1].key)
	}
	pk.mu.Unlock()
}

// Sanity test that MainPrepareContext works end-to-end against an HTTP mock slot server
// without holding locks across network calls (checked under -race).
func TestMainPrepareContextRaceAndPrePark(t *testing.T) {
	dir := t.TempDir()
	savedFiles := map[string]bool{}
	srvHTTP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, "/slots/") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		act := r.URL.Query().Get("action")
		var body struct {
			Filename string `json:"filename"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		switch act {
		case "save":
			_ = os.WriteFile(filepath.Join(dir, body.Filename), bytes.Repeat([]byte("k"), 1024), 0o600)
			savedFiles[body.Filename] = true
			_ = json.NewEncoder(w).Encode(map[string]int{"n_saved": 1024})
		case "restore":
			if !savedFiles[body.Filename] {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]int{"n_restored": 1024})
		case "erase":
			_ = json.NewEncoder(w).Encode(map[string]int{"n_erased": 1024})
		}
	}))
	defer srvHTTP.Close()

	pk := newMindParkWith(Mind{
		Name:  "main",
		Path:  "sha|build|q4_0",
		Shape: fit.CardsShape{Shape: fit.Shape{Slots: 1, KVType: "q4_0"}},
	}, dir, 1<<20, 4)
	pk.baseURL = srvHTTP.URL

	_, st1, rel1 := pk.prepare(context.Background(), "alpha", "", -1, 2, nil, "main")
	rel1()
	_, st2, rel2 := pk.prepare(context.Background(), "alpha", "", -1, 2, nil, "main")
	rel2()
	_, st3, rel3 := pk.prepare(context.Background(), "beta", "", -1, 2, nil, "main")
	rel3()
	_, st4, rel4 := pk.prepare(context.Background(), "alpha", "", -1, 2, nil, "main")
	rel4()
	if st1 != "cold" || st2 != "vram_hit" || st3 != "cold" || st4 != "park_swapped" {
		t.Fatalf("states = (%s, %s, %s, %s)", st1, st2, st3, st4)
	}
}
