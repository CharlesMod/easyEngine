package run

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// ContextKeyHeader identifies a logical working context (e.g. a bee's executive
// thread or a Calyx focus trace) so easyEngine can keep its slot warm in VRAM
// and transparently park/restore KV snapshots when all slots are occupied.
const (
	ContextKeyHeader      = "X-Context-Key"
	ContextSeedHeader     = "X-Context-Seed"
	ContextSaveSeedHeader = "X-Context-Save-Seed"
	ContextStateHeader    = "X-Easy-Context-State"
)

const (
	defaultParkMaxBytes = 12 << 30 // 12 GiB bounded LRU cap per mind
	minParkTokens       = 256      // skip saving tiny/empty slots
	parkIndexFile       = "park-index.json"
)

type parkSlot struct {
	busy    bool
	key     string
	keeper  bool // true when held by PrioKeeper (prio 0): protected from LRU eviction while non-keeper idle slots exist
	lastUse time.Time
}

type parkedEntry struct {
	Key     string    `json:"key"`
	File    string    `json:"file"`
	Tokens  int       `json:"tokens"`
	Bytes   int64     `json:"bytes"`
	Seed    bool      `json:"seed,omitempty"`
	LastUse time.Time `json:"last_use"`
}

type parkSlotSnapshot struct {
	Slot   int    `json:"slot"`
	Key    string `json:"key"`
	Keeper bool   `json:"keeper,omitempty"`
}

type parkIndex struct {
	ModelPath string             `json:"model_path"`
	KVType    string             `json:"kv_type"`
	Slots     int                `json:"slots"`
	Entries   []parkedEntry      `json:"entries"`
	LiveSlots []parkSlotSnapshot `json:"live_slots,omitempty"`
}

// PrepareResult summarizes a zero-inference POST /minds/<name>/prepare call.
type PrepareResult struct {
	State      string `json:"state"` // vram_hit | ram_restored | park_swapped | seed_forked | cold | busy | not_ready
	Slot       int    `json:"slot"`
	HasKey     bool   `json:"has_key"`
	HasSeed    bool   `json:"has_seed"`
	ParkedKeys int    `json:"parked_keys"`
}

// ParkStatus summarizes live slots and persisted parked/seed entries for GET /minds/<name>/prepare.
type ParkStatus struct {
	Ready   bool           `json:"ready"`
	Slots   []ParkSlotView `json:"slots"`
	Entries []parkedEntry  `json:"entries"`
}

// ParkSlotView describes one live VRAM slot in ParkStatus.
type ParkSlotView struct {
	Slot   int    `json:"slot"`
	Key    string `json:"key,omitempty"`
	Keeper bool   `json:"keeper,omitempty"`
	Busy   bool   `json:"busy"`
}

type mindPark struct {
	mu         sync.Mutex
	modelPath  string
	kvType     string
	ctxPerSlot int
	slotsDir   string
	baseURL    string
	maxBytes   int64
	slots      []parkSlot
	parked     map[string]*parkedEntry
	savedLive  []parkSlotSnapshot // loaded from park-index.json; bound onto slots that layBackMind restored
	// slotCall overrides slotCallMind in deterministic unit tests.
	slotCall func(url, action, file string, slot int) (int, error)
}

func newMindPark(m Mind, slotsDir string, maxBytes int64) *mindPark {
	n := m.Shape.Slots
	if n <= 0 {
		n = 1
	}
	if maxBytes < 0 {
		maxBytes = defaultParkMaxBytes
	}
	pk := &mindPark{
		modelPath:  m.Path,
		kvType:     m.Shape.KVType,
		ctxPerSlot: m.Shape.CtxPerSlot,
		slotsDir:   slotsDir,
		baseURL:    fmt.Sprintf("http://127.0.0.1:%d", m.Port),
		maxBytes:   maxBytes,
		slots:      make([]parkSlot, n),
		parked:     map[string]*parkedEntry{},
		slotCall:   slotCallMind,
	}
	pk.loadIndex()
	return pk
}

func (pk *mindPark) loadIndex() {
	if pk.slotsDir == "" {
		return
	}
	idxPath := filepath.Join(pk.slotsDir, parkIndexFile)
	b, err := os.ReadFile(idxPath)
	keepFiles := map[string]bool{}
	var idx parkIndex
	compatible := err == nil && json.Unmarshal(b, &idx) == nil &&
		idx.ModelPath == pk.modelPath &&
		idx.KVType == pk.kvType &&
		idx.Slots == len(pk.slots)

	if compatible {
		for _, e := range idx.Entries {
			if e.Key == "" || e.File == "" {
				continue
			}
			if pk.ctxPerSlot > 0 && e.Tokens > pk.ctxPerSlot {
				continue
			}
			st, serr := os.Stat(filepath.Join(pk.slotsDir, e.File))
			if serr != nil || st.IsDir() || st.Size() <= 0 {
				continue
			}
			cp := e
			cp.Bytes = st.Size()
			pk.parked[cp.Key] = &cp
			keepFiles[cp.File] = true
		}
		pk.savedLive = idx.LiveSlots
	}

	// Garbage-collect any orphaned or incompatible park-*.bin / seed-*.bin files
	// so disk space is never leaked across model/shape changes or crashes.
	for _, pat := range []string{"park-*.bin", "seed-*.bin"} {
		if matches, gerr := filepath.Glob(filepath.Join(pk.slotsDir, pat)); gerr == nil {
			for _, p := range matches {
				if !keepFiles[filepath.Base(p)] {
					_ = os.Remove(p)
				}
			}
		}
	}
	if !compatible && err == nil {
		_ = os.Remove(idxPath)
	}
}

func (pk *mindPark) saveIndexLocked() {
	if pk.slotsDir == "" {
		return
	}
	if err := os.MkdirAll(pk.slotsDir, 0o755); err != nil {
		return
	}
	entries := make([]parkedEntry, 0, len(pk.parked))
	for _, e := range pk.parked {
		entries = append(entries, *e)
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Key < entries[j].Key })
	live := make([]parkSlotSnapshot, 0, len(pk.slots))
	for i, sl := range pk.slots {
		if sl.key != "" {
			live = append(live, parkSlotSnapshot{Slot: i, Key: sl.key, Keeper: sl.keeper})
		}
	}
	idx := parkIndex{
		ModelPath: pk.modelPath,
		KVType:    pk.kvType,
		Slots:     len(pk.slots),
		Entries:   entries,
		LiveSlots: live,
	}
	b, err := json.Marshal(idx)
	if err != nil {
		return
	}
	tmp := filepath.Join(pk.slotsDir, parkIndexFile+".tmp")
	if os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, filepath.Join(pk.slotsDir, parkIndexFile))
	}
}

func parkFileName(key string) string {
	sum := sha256.Sum256([]byte(key))
	return "park-" + hex.EncodeToString(sum[:8]) + ".bin"
}

func seedFileName(seed string) string {
	sum := sha256.Sum256([]byte(seed))
	return "seed-" + hex.EncodeToString(sum[:8]) + ".bin"
}

// recoverParkOnLayBack initializes mr.park immediately when a mind finishes
// laying back its saved slots so persisted park-*.bin / seed-*.bin snapshots
// and restored live slot assignments are immediately available (0ms vram_hit
// on turn 1 after restart).
func (s *Supervisor) recoverParkOnLayBack(mr *mindRun, held map[int]int) {
	if mr == nil {
		return
	}
	s.minds.mu.Lock()
	if mr.park == nil {
		mr.park = newMindPark(mr.Mind, s.mindSlots(mr.Name), computeParkBudget(s.mindSlots(mr.Name)))
	}
	pk := mr.park
	s.minds.mu.Unlock()

	pk.mu.Lock()
	now := time.Now()
	for _, snap := range pk.savedLive {
		if snap.Slot >= 0 && snap.Slot < len(pk.slots) && held[snap.Slot] > 0 && snap.Key != "" {
			pk.slots[snap.Slot].key = snap.Key
			pk.slots[snap.Slot].keeper = snap.Keeper
			pk.slots[snap.Slot].lastUse = now
		}
	}
	pk.savedLive = nil
	pk.mu.Unlock()
}

// saveParkOnStop persists live slot assignments (and parks active named contexts)
// right before a mind stops cleanly so restarts recover both slot keys and parked KV.
func (s *Supervisor) saveParkOnStop(mr *mindRun) {
	if mr == nil || mr.park == nil {
		return
	}
	pk := mr.park
	pk.mu.Lock()
	type snapReq struct {
		slot int
		key  string
	}
	var toPark []snapReq
	for i, sl := range pk.slots {
		if sl.key != "" && !sl.busy {
			// Skip re-saving immutable seed keys directly as mutable park files.
			if ent := pk.parked[sl.key]; ent != nil && ent.Seed {
				continue
			}
			toPark = append(toPark, snapReq{slot: i, key: sl.key})
		}
	}
	callFn := pk.slotCall
	baseURL := pk.baseURL
	slotsDir := pk.slotsDir
	maxBytes := pk.maxBytes
	pk.mu.Unlock()

	if maxBytes > 0 {
		for _, req := range toPark {
			f := parkFileName(req.key)
			n, err := callFn(baseURL, "save", f, req.slot)
			if err == nil && n >= minParkTokens {
				var sz int64
				if st, serr := os.Stat(filepath.Join(slotsDir, f)); serr == nil {
					sz = st.Size()
				}
				pk.mu.Lock()
				pk.parked[req.key] = &parkedEntry{
					Key:     req.key,
					File:    f,
					Tokens:  n,
					Bytes:   sz,
					LastUse: time.Now(),
				}
				pk.evictLocked()
				pk.mu.Unlock()
			}
		}
	}
	pk.mu.Lock()
	pk.saveIndexLocked()
	pk.mu.Unlock()
}

// MindPrepareContext assigns a server slot for logical context key on mind,
// hitting warm VRAM when already resident, or parking the LRU idle slot and
// restoring key's snapshot when all slots are occupied by other contexts.
// Must be called after MindAdmit has granted a slot turn (step-boundary flip-flop).
func (s *Supervisor) MindPrepareContext(ctx context.Context, mind, key string, askedSlot int) (slot int, state string, release func()) {
	return s.MindPrepareContextWithOptions(ctx, mind, key, "", askedSlot, 2)
}

// MindPrepareContextWithOptions extends MindPrepareContext with optional
// immutable seed fork-on-restore (seedKey) and priority-aware keeper slot
// protection (prio == 0 protects the slot from LRU eviction while non-keeper
// idle slots exist).
func (s *Supervisor) MindPrepareContextWithOptions(ctx context.Context, mind, key, seedKey string, askedSlot, prio int) (slot int, state string, release func()) {
	key = strings.TrimSpace(key)
	seedKey = strings.TrimSpace(seedKey)
	if key == "" {
		return -1, "", func() {}
	}
	pk := s.ensureMindPark(mind)
	if pk == nil {
		return -1, "", func() {}
	}
	return pk.prepare(ctx, key, seedKey, askedSlot, prio, s.logf, mind)
}

// MindSaveSeed snapshots slot's KV cache on mind into an immutable seed-*.bin
// file under seedKey so future flights can fork-on-restore without overwriting
// or polluting the seed prefix.
func (s *Supervisor) MindSaveSeed(_ context.Context, mind, seedKey string, slot int) (int, error) {
	seedKey = strings.TrimSpace(seedKey)
	if seedKey == "" || slot < 0 {
		return 0, fmt.Errorf("invalid seed key or slot")
	}
	pk := s.ensureMindPark(mind)
	if pk == nil {
		return 0, fmt.Errorf("mind %s not ready", mind)
	}
	return pk.saveSeed(seedKey, slot, s.logf, mind)
}

// MindPreloadContext performs a non-blocking, zero-inference KV slot restore
// for POST /minds/<name>/prepare. It never wakes a sleeping mind, never waits
// behind busy inference, and never evicts a warm slot when neither key nor
// seedKey has a saved snapshot to restore.
func (s *Supervisor) MindPreloadContext(ctx context.Context, mind, key, seedKey string, prio int) PrepareResult {
	key = strings.TrimSpace(key)
	seedKey = strings.TrimSpace(seedKey)
	pk := s.ensureMindPark(mind)
	if pk == nil {
		return PrepareResult{State: "not_ready", Slot: -1}
	}
	return pk.preload(ctx, key, seedKey, prio, s.logf, mind)
}

// MindParkStatus returns the live slot assignments and persisted parked/seed
// snapshot metadata for GET /minds/<name>/prepare.
func (s *Supervisor) MindParkStatus(mind string) ParkStatus {
	pk := s.ensureMindPark(mind)
	if pk == nil {
		return ParkStatus{Ready: false}
	}
	return pk.status()
}

func (s *Supervisor) ensureMindPark(mind string) *mindPark {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	mr := s.minds.m[mind]
	if mr == nil || mr.Phase != "ready" {
		return nil
	}
	if mr.park == nil {
		mr.park = newMindPark(mr.Mind, s.mindSlots(mind), computeParkBudget(s.mindSlots(mind)))
	}
	return mr.park
}

func (pk *mindPark) status() ParkStatus {
	pk.mu.Lock()
	defer pk.mu.Unlock()
	out := ParkStatus{
		Ready:   true,
		Slots:   make([]ParkSlotView, len(pk.slots)),
		Entries: make([]parkedEntry, 0, len(pk.parked)),
	}
	for i, sl := range pk.slots {
		out.Slots[i] = ParkSlotView{Slot: i, Key: sl.key, Keeper: sl.keeper, Busy: sl.busy}
	}
	for _, e := range pk.parked {
		out.Entries = append(out.Entries, *e)
	}
	sort.Slice(out.Entries, func(i, j int) bool { return out.Entries[i].Key < out.Entries[j].Key })
	return out
}

func (pk *mindPark) saveSeed(seedKey string, slot int, logf func(string, ...any), mind string) (int, error) {
	pk.mu.Lock()
	if slot < 0 || slot >= len(pk.slots) {
		pk.mu.Unlock()
		return 0, fmt.Errorf("slot %d out of range", slot)
	}
	if ent := pk.parked[seedKey]; ent != nil && ent.Seed && ent.File != "" {
		if st, serr := os.Stat(filepath.Join(pk.slotsDir, ent.File)); serr == nil && !st.IsDir() && st.Size() > 0 {
			toks := ent.Tokens
			ent.LastUse = time.Now()
			pk.mu.Unlock()
			return toks, nil
		}
	}
	callFn := pk.slotCall
	baseURL := pk.baseURL
	slotsDir := pk.slotsDir
	pk.mu.Unlock()

	f := seedFileName(seedKey)
	n, err := callFn(baseURL, "save", f, slot)
	if err != nil {
		return 0, err
	}
	if n < minParkTokens {
		_ = os.Remove(filepath.Join(slotsDir, f))
		return n, nil
	}
	var sz int64
	if st, serr := os.Stat(filepath.Join(slotsDir, f)); serr == nil {
		sz = st.Size()
	}
	pk.mu.Lock()
	pk.parked[seedKey] = &parkedEntry{
		Key:     seedKey,
		File:    f,
		Tokens:  n,
		Bytes:   sz,
		Seed:    true,
		LastUse: time.Now(),
	}
	pk.evictLocked()
	pk.saveIndexLocked()
	pk.mu.Unlock()
	if logf != nil {
		logf("mind %s: saved immutable KV seed %s from slot %d (%d tokens, %.1f MiB)", mind, seedKey, slot, n, float64(sz)/(1<<20))
	}
	return n, nil
}

func (pk *mindPark) preload(ctx context.Context, key, seedKey string, prio int, logf func(string, ...any), mind string) PrepareResult {
	pk.mu.Lock()
	hasKey := key != "" && pk.parked[key] != nil
	hasSeed := seedKey != "" && pk.parked[seedKey] != nil
	parkedCount := len(pk.parked)
	if key != "" {
		for i, sl := range pk.slots {
			if sl.key == key {
				pk.slots[i].lastUse = time.Now()
				if prio == 0 {
					pk.slots[i].keeper = true
				}
				pk.mu.Unlock()
				return PrepareResult{
					State:      "vram_hit",
					Slot:       i,
					HasKey:     true,
					HasSeed:    hasSeed,
					ParkedKeys: parkedCount,
				}
			}
		}
	}
	// Do not evict an active VRAM slot during a speculative preload if we have
	// neither a parked snapshot for key nor a seed to restore.
	if !hasKey && !hasSeed {
		pk.mu.Unlock()
		return PrepareResult{
			State:      "cold",
			Slot:       -1,
			HasKey:     false,
			HasSeed:    false,
			ParkedKeys: parkedCount,
		}
	}
	pk.mu.Unlock()

	targetKey := key
	if targetKey == "" {
		targetKey = seedKey
	}
	sl, st, rel := pk.prepare(ctx, targetKey, seedKey, -1, prio, logf, mind)
	rel()
	return PrepareResult{
		State:      st,
		Slot:       sl,
		HasKey:     hasKey || st == "vram_hit" || st == "ram_restored" || st == "park_swapped" || st == "seed_forked",
		HasSeed:    hasSeed,
		ParkedKeys: parkedCount,
	}
}

func (pk *mindPark) prepare(_ context.Context, key, seedKey string, askedSlot, prio int, logf func(string, ...any), mind string) (int, string, func()) {
	now := time.Now()
	pk.mu.Lock()
	chosen := -1
	vramHit := false

	if askedSlot >= 0 && askedSlot < len(pk.slots) && !pk.slots[askedSlot].busy {
		chosen = askedSlot
		vramHit = pk.slots[chosen].key == key
	} else {
		// 1. Prefer an idle slot already holding this context key in VRAM (0ms hit).
		for i := range pk.slots {
			if !pk.slots[i].busy && pk.slots[i].key == key {
				chosen = i
				vramHit = true
				break
			}
		}
		// 2. Otherwise prefer a never-used empty idle slot.
		if chosen < 0 {
			for i := range pk.slots {
				if !pk.slots[i].busy && pk.slots[i].key == "" {
					chosen = i
					break
				}
			}
		}
		// 3. Otherwise evict the least-recently-used NON-KEEPER idle slot first,
		//    protecting PrioKeeper (prio 0) slots whenever another idle slot exists.
		if chosen < 0 {
			for i := range pk.slots {
				if pk.slots[i].busy || pk.slots[i].keeper {
					continue
				}
				if chosen < 0 || pk.slots[i].lastUse.Before(pk.slots[chosen].lastUse) {
					chosen = i
				}
			}
		}
		// 4. Fallback: all idle slots are keeper slots (e.g. 1-slot mind); evict LRU
		//    idle slot (parking its KV safely first).
		if chosen < 0 {
			for i := range pk.slots {
				if pk.slots[i].busy {
					continue
				}
				if chosen < 0 || pk.slots[i].lastUse.Before(pk.slots[chosen].lastUse) {
					chosen = i
				}
			}
		}
	}

	if chosen < 0 {
		pk.mu.Unlock()
		return -1, "busy", func() {}
	}

	oldKey := pk.slots[chosen].key
	pk.slots[chosen].busy = true
	pk.slots[chosen].lastUse = now
	if prio == 0 {
		pk.slots[chosen].keeper = true
	} else if !vramHit {
		pk.slots[chosen].keeper = false
	}
	var restoreEnt *parkedEntry
	fromSeed := false
	if ent := pk.parked[key]; ent != nil {
		cp := *ent
		restoreEnt = &cp
	} else if seedKey != "" {
		if ent := pk.parked[seedKey]; ent != nil {
			cp := *ent
			restoreEnt = &cp
			fromSeed = true
		}
	}
	oldIsSeed := false
	if oldKey != "" {
		if ent := pk.parked[oldKey]; ent != nil && ent.Seed {
			oldIsSeed = true
		}
	}
	callFn := pk.slotCall
	baseURL := pk.baseURL
	slotsDir := pk.slotsDir
	pk.mu.Unlock()

	release := func() {
		pk.mu.Lock()
		if chosen >= 0 && chosen < len(pk.slots) {
			pk.slots[chosen].busy = false
			pk.slots[chosen].lastUse = time.Now()
		}
		pk.mu.Unlock()
	}

	if vramHit {
		return chosen, "vram_hit", release
	}

	// Step A: Park the displaced context's KV state before overwriting this slot.
	// Never overwrite an immutable seed entry with a mutable conversation snapshot.
	didParkOld := false
	if oldKey != "" && oldKey != key && !oldIsSeed && pk.maxBytes > 0 {
		oldFile := parkFileName(oldKey)
		n, err := callFn(baseURL, "save", oldFile, chosen)
		if err == nil && n >= minParkTokens {
			var sz int64
			if st, serr := os.Stat(filepath.Join(slotsDir, oldFile)); serr == nil {
				sz = st.Size()
			}
			pk.mu.Lock()
			pk.parked[oldKey] = &parkedEntry{
				Key:     oldKey,
				File:    oldFile,
				Tokens:  n,
				Bytes:   sz,
				LastUse: time.Now(),
			}
			pk.evictLocked()
			pk.saveIndexLocked()
			pk.mu.Unlock()
			didParkOld = true
			if logf != nil {
				logf("mind %s: parked context %s from slot %d (%d tokens, %.1f MiB)", mind, oldKey, chosen, n, float64(sz)/(1<<20))
			}
		} else {
			_ = os.Remove(filepath.Join(slotsDir, oldFile))
		}
	}

	// Step B: Restore the incoming context's parked KV snapshot (or fork from its
	// immutable seed prefix) if available.
	restored := false
	if restoreEnt != nil {
		if n, err := callFn(baseURL, "restore", restoreEnt.File, chosen); err == nil && n > 0 {
			restored = true
			pk.mu.Lock()
			if cur := pk.parked[restoreEnt.Key]; cur != nil {
				cur.LastUse = time.Now()
			}
			pk.mu.Unlock()
			if logf != nil {
				if fromSeed {
					logf("mind %s: forked immutable seed %s for context %s into slot %d (%d tokens)", mind, restoreEnt.Key, key, chosen, n)
				} else {
					logf("mind %s: restored context %s into slot %d (%d tokens)", mind, key, chosen, n)
				}
			}
		}
	}

	pk.mu.Lock()
	pk.slots[chosen].key = key
	pk.slots[chosen].keeper = (prio == 0)
	pk.slots[chosen].lastUse = time.Now()
	pk.saveIndexLocked()
	pk.mu.Unlock()

	switch {
	case restored && fromSeed:
		return chosen, "seed_forked", release
	case restored && didParkOld:
		return chosen, "park_swapped", release
	case restored:
		return chosen, "ram_restored", release
	default:
		return chosen, "cold", release
	}
}

func computeParkBudget(dir string) int64 {
	freeMiB, err := diskFree(dir)
	if err != nil {
		return defaultParkMaxBytes
	}
	const minHeadroomMiB = 4096
	if freeMiB <= minHeadroomMiB {
		return 0
	}
	availBytes := int64(freeMiB-minHeadroomMiB) * (1 << 20) / 2
	if availBytes > defaultParkMaxBytes {
		return defaultParkMaxBytes
	}
	return availBytes
}

func (pk *mindPark) evictLocked() {
	if pk.maxBytes <= 0 {
		return
	}
	var total int64
	var normal, seeds []*parkedEntry
	for _, e := range pk.parked {
		total += e.Bytes
		if e.Seed {
			seeds = append(seeds, e)
		} else {
			normal = append(normal, e)
		}
	}
	if total <= pk.maxBytes {
		return
	}
	sort.Slice(normal, func(i, j int) bool { return normal[i].LastUse.Before(normal[j].LastUse) })
	sort.Slice(seeds, func(i, j int) bool { return seeds[i].LastUse.Before(seeds[j].LastUse) })
	// Evict mutable parked snapshots first; only evict immutable seeds if seeds
	// alone exceed the total byte budget.
	for _, group := range [][]*parkedEntry{normal, seeds} {
		for _, e := range group {
			if total <= pk.maxBytes {
				return
			}
			_ = os.Remove(filepath.Join(pk.slotsDir, e.File))
			delete(pk.parked, e.Key)
			total -= e.Bytes
		}
	}
}
