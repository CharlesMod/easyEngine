package run

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/lifecycle"
)

// ContextKeyHeader identifies a logical working context so easyEngine can keep its slot warm in
// VRAM and transparently park/restore KV snapshots when all slots are occupied or under pressure.
const (
	ContextKeyHeader      = "X-Context-Key"
	ContextSeedHeader     = "X-Context-Seed"
	ContextSaveSeedHeader = "X-Context-Save-Seed"
	ContextStateHeader    = "X-Easy-Context-State"
)

const (
	defaultParkMaxBytes = 4 << 30 // 4 GiB default bounded LRU cap per cache dir (matches settings.DefaultSlotCacheMaxMiB)
	minParkTokens       = 4096    // skip disk-parking small contexts that are faster to re-prefill than serialize (hybrid states can be ~600 MiB)
	minSeedTokens       = 512     // immutable Band-1 seeds are saved once and reused across many turns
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

type parkIndexDisk struct {
	ModelPath string             `json:"model_path"`
	KVType    string             `json:"kv_type"`
	Slots     int                `json:"slots,omitempty"`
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
	maxFiles   int
	slots      []parkSlot
	parked     map[string]*parkedEntry
	savedLive  []parkSlotSnapshot // loaded from park-index.json; bound onto slots that layBackMind restored
	// slotCall and slotTokens override HTTP calls in deterministic unit tests.
	slotCall   func(url, action, file string, slot int) (int, error)
	slotTokens func(url string, slot int) (int, bool)
}

// slotTokensMind reads slot's current cached token count from llama-server's
// in-memory GET /slots metadata before issuing a blocking disk action=save.
func slotTokensMind(baseURL string, slot int) (int, bool) {
	if baseURL == "" || slot < 0 {
		return 0, false
	}
	// Clock: a short timeout on one local loopback metadata read.
	c := &http.Client{Timeout: 2 * time.Second}
	r, err := c.Get(baseURL + "/slots")
	if err != nil {
		return 0, false
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return 0, false
	}
	var raw []struct {
		ID            int `json:"id"`
		NPromptTokens int `json:"n_prompt_tokens"`
		NTokens       int `json:"n_tokens"`
	}
	if json.NewDecoder(io.LimitReader(r.Body, 1<<22)).Decode(&raw) != nil {
		return 0, false
	}
	for _, x := range raw {
		if x.ID == slot {
			toks := x.NPromptTokens
			if x.NTokens > toks {
				toks = x.NTokens
			}
			return toks, true
		}
	}
	return 0, false
}

func shouldSkipSmallPark(tokensFn func(string, int) (int, bool), baseURL string, slot int) (int, bool) {
	if tokensFn == nil {
		return 0, false
	}
	if toks, ok := tokensFn(baseURL, slot); ok && toks < minParkTokens {
		return toks, true
	}
	return 0, false
}

func newMindPark(m Mind, slotsDir string, maxBytes int64) *mindPark {
	return newMindParkWith(m, slotsDir, maxBytes, 0)
}

func newMindParkWith(m Mind, slotsDir string, maxBytes int64, maxFiles int) *mindPark {
	n := m.Shape.Slots
	if n <= 0 {
		n = 1
	}
	if maxBytes < 0 {
		maxBytes = defaultParkMaxBytes
	}
	if maxFiles < 0 {
		maxFiles = 0
	}
	if slotsDir != "" {
		_ = os.MkdirAll(slotsDir, 0o700)
	}
	pk := &mindPark{
		modelPath:  m.Path,
		kvType:     m.Shape.KVType,
		ctxPerSlot: m.Shape.CtxPerSlot,
		slotsDir:   slotsDir,
		baseURL:    fmt.Sprintf("http://127.0.0.1:%d", m.Port),
		maxBytes:   maxBytes,
		maxFiles:   maxFiles,
		slots:      make([]parkSlot, n),
		parked:     map[string]*parkedEntry{},
		slotCall:   slotCallMind,
		slotTokens: slotTokensMind,
	}
	pk.rehydrateFromDisk()
	return pk
}

func isParkOrSeedFile(name string) bool {
	return parkFileRe.MatchString(name) || seedFileRe.MatchString(name)
}

// rehydrateFromDisk loads compatible parked X-Context-Key and immutable seed entries from
// park-index.json (so parked sessions and seeds survive shrink/reshape/yield/process restarts)
// and cleans stale or orphan park-*.bin / seed-*.bin files safely within slotsDir.
func (pk *mindPark) rehydrateFromDisk() {
	if !realDir(pk.slotsDir) {
		return
	}
	idxPath := filepath.Join(pk.slotsDir, parkIndexFile)
	keep := map[string]bool{}
	if pk.maxBytes > 0 {
		if b, err := os.ReadFile(idxPath); err == nil {
			var idx parkIndexDisk
			compatible := json.Unmarshal(b, &idx) == nil &&
				idx.ModelPath == pk.modelPath &&
				idx.KVType == pk.kvType &&
				(idx.Slots == 0 || idx.Slots == len(pk.slots))
			if compatible {
				for _, e := range idx.Entries {
					if e.Key == "" || !isParkOrSeedFile(e.File) {
						continue
					}
					if pk.ctxPerSlot > 0 && e.Tokens > pk.ctxPerSlot {
						continue
					}
					full, ok := confineSlotPath(pk.slotsDir, e.File)
					if !ok {
						continue
					}
					fi, err := os.Lstat(full)
					if err != nil || !fi.Mode().IsRegular() || fi.Size() <= 0 {
						continue
					}
					lu := e.LastUse
					if lu.IsZero() {
						lu = fi.ModTime()
					}
					cp := e
					cp.Bytes = fi.Size()
					cp.LastUse = lu
					pk.parked[cp.Key] = &cp
					keep[cp.File] = true
				}
				pk.savedLive = idx.LiveSlots
			} else {
				_ = os.Remove(idxPath)
			}
		}
	} else {
		_ = os.Remove(idxPath)
	}
	if ents, err := os.ReadDir(pk.slotsDir); err == nil {
		for _, e := range ents {
			name := e.Name()
			if isParkOrSeedFile(name) && !keep[name] {
				safeRemoveSlotFile(pk.slotsDir, name)
			}
		}
	}
	if len(pk.parked) > 0 {
		pk.evictLocked()
		pk.saveIndexLocked()
	}
}

func (pk *mindPark) saveIndexLocked() {
	if !realDir(pk.slotsDir) {
		return
	}
	idxPath := filepath.Join(pk.slotsDir, parkIndexFile)
	live := make([]parkSlotSnapshot, 0, len(pk.slots))
	for i, sl := range pk.slots {
		if sl.key != "" {
			live = append(live, parkSlotSnapshot{Slot: i, Key: sl.key, Keeper: sl.keeper})
		}
	}
	if len(pk.parked) == 0 && len(live) == 0 {
		_ = os.Remove(idxPath)
		return
	}
	entries := make([]parkedEntry, 0, len(pk.parked))
	for _, e := range pk.parked {
		entries = append(entries, *e)
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Key < entries[j].Key
	})
	idx := parkIndexDisk{
		ModelPath: pk.modelPath,
		KVType:    pk.kvType,
		Slots:     len(pk.slots),
		Entries:   entries,
		LiveSlots: live,
	}
	if b, err := json.MarshalIndent(idx, "", "  "); err == nil {
		_ = lifecycle.WriteFileAtomic(idxPath, b, 0o600)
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
		dir := s.mindSlots(mr.Name)
		enabled, maxBytes, maxFiles, _ := s.effectiveKVTierBudget(dir)
		if !enabled {
			maxBytes, maxFiles = 0, 0
		}
		mr.park = newMindParkWith(mr.Mind, dir, maxBytes, maxFiles)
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
	tokensFn := pk.slotTokens
	baseURL := pk.baseURL
	slotsDir := pk.slotsDir
	maxBytes := pk.maxBytes
	pk.mu.Unlock()

	if maxBytes > 0 {
		for _, req := range toPark {
			if _, skip := shouldSkipSmallPark(tokensFn, baseURL, req.slot); skip {
				continue
			}
			f := parkFileName(req.key)
			full, ok := confineSlotPath(slotsDir, f)
			if !ok {
				continue
			}
			n, err := callFn(baseURL, "save", f, req.slot)
			if err == nil && n >= minParkTokens {
				var sz int64
				if st, serr := os.Lstat(full); serr == nil && st.Mode().IsRegular() {
					sz = st.Size()
				}
				nowSave := time.Now()
				_ = os.Chtimes(full, nowSave, nowSave)
				pk.mu.Lock()
				pk.parked[req.key] = &parkedEntry{
					Key:     req.key,
					File:    f,
					Tokens:  n,
					Bytes:   sz,
					LastUse: nowSave,
				}
				pk.evictLocked()
				pk.mu.Unlock()
			} else {
				safeRemoveSlotFile(slotsDir, f)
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
	if mr == nil || mr.Phase != "ready" || (mr.Backend != "" && mr.Backend != string(RunnerLlama)) {
		return nil
	}
	if mr.park == nil {
		dir := s.mindSlots(mind)
		enabled, maxBytes, maxFiles, _ := s.effectiveKVTierBudget(dir)
		if !enabled {
			maxBytes, maxFiles = 0, 0
		}
		mr.park = newMindParkWith(mr.Mind, dir, maxBytes, maxFiles)
	}
	return mr.park
}

// MainPrepareContext assigns a server slot for logical context key on the main llama-server
// instance, sharing the same bounded LRU disk spill tier under <data>/contexts.
func (s *Supervisor) MainPrepareContext(ctx context.Context, key string, askedSlot int) (slot int, state string, release func()) {
	key = strings.TrimSpace(key)
	if key == "" {
		return -1, "", func() {}
	}
	s.mu.Lock()
	phase := s.phase
	srv := s.srv
	s.mu.Unlock()
	if phase != "ready" || srv == nil || srv.proc == nil || srv.proc.Exited() || (srv.runner != "" && srv.runner != RunnerLlama) {
		return -1, "", func() {}
	}
	srv.parkMu.Lock()
	if srv.park == nil {
		dir := s.contextsDir()
		enabled, maxBytes, maxFiles, _ := s.effectiveKVTierBudget(dir)
		if !enabled {
			maxBytes, maxFiles = 0, 0
		}
		m := Mind{
			Name:  "main",
			Path:  srv.ctxKey.String(),
			Port:  srv.port,
			Shape: fit.CardsShape{Shape: srv.shape},
		}
		srv.park = newMindParkWith(m, dir, maxBytes, maxFiles)
	}
	pk := srv.park
	srv.parkMu.Unlock()
	return pk.prepare(ctx, key, "", askedSlot, 2, s.logf, "main")
}

// ParkMindIdleContexts parks all idle slots holding an X-Context-Key on mind to disk (and
// optionally erases them from VRAM to relieve memory pressure). Safe to call before a shrink,
// reshape, or GPU yield.
func (s *Supervisor) ParkMindIdleContexts(name string, erase bool) (parked, tokens int) {
	s.minds.mu.Lock()
	mr := s.minds.m[name]
	if mr == nil || mr.Phase != "ready" || (mr.Backend != "" && mr.Backend != string(RunnerLlama)) || mr.park == nil {
		s.minds.mu.Unlock()
		return 0, 0
	}
	pk := mr.park
	s.minds.mu.Unlock()
	return pk.parkIdleSlots(erase, s.logf, name)
}

// ParkAllIdleContexts parks idle X-Context-Key slots across every ready llama mind and the main
// server. Returns the total number of slots parked.
func (s *Supervisor) ParkAllIdleContexts(erase bool) int {
	total := 0
	s.minds.mu.Lock()
	var names []string
	for n, mr := range s.minds.m {
		if mr.Phase == "ready" && (mr.Backend == "" || mr.Backend == string(RunnerLlama)) && mr.park != nil {
			names = append(names, n)
		}
	}
	s.minds.mu.Unlock()
	sort.Strings(names)
	for _, n := range names {
		p, _ := s.ParkMindIdleContexts(n, erase)
		total += p
	}
	s.mu.Lock()
	srv := s.srv
	s.mu.Unlock()
	if srv != nil {
		p, _ := s.parkMainIdleContexts(srv, erase)
		total += p
	}
	return total
}

func (s *Supervisor) parkMainIdleContexts(srv *server, erase bool) (int, int) {
	if srv == nil || srv.proc == nil || srv.proc.Exited() || (srv.runner != "" && srv.runner != RunnerLlama) {
		return 0, 0
	}
	srv.parkMu.Lock()
	pk := srv.park
	srv.parkMu.Unlock()
	if pk == nil {
		return 0, 0
	}
	return pk.parkIdleSlots(erase, s.logf, "main")
}

// parkIdleSlots saves every idle slot currently holding a logical context key to disk,
// persists park-index.json, enforces LRU byte/file caps, and when erase is true clears the slot
// in llama-server to immediately free VRAM.
func (pk *mindPark) parkIdleSlots(erase bool, logf func(string, ...any), mind string) (parked, tokens int) {
	type target struct {
		slot int
		key  string
	}
	pk.mu.Lock()
	if pk.maxBytes <= 0 {
		pk.mu.Unlock()
		return 0, 0
	}
	var todo []target
	for i := range pk.slots {
		if !pk.slots[i].busy && pk.slots[i].key != "" {
			if ent := pk.parked[pk.slots[i].key]; ent != nil && ent.Seed {
				continue
			}
			pk.slots[i].busy = true
			todo = append(todo, target{slot: i, key: pk.slots[i].key})
		}
	}
	callFn := pk.slotCall
	tokensFn := pk.slotTokens
	baseURL := pk.baseURL
	slotsDir := pk.slotsDir
	pk.mu.Unlock()

	if len(todo) == 0 {
		return 0, 0
	}
	defer func() {
		pk.mu.Lock()
		for _, t := range todo {
			if t.slot >= 0 && t.slot < len(pk.slots) {
				pk.slots[t.slot].busy = false
			}
		}
		pk.mu.Unlock()
	}()

	for _, t := range todo {
		if _, skip := shouldSkipSmallPark(tokensFn, baseURL, t.slot); skip {
			if erase {
				if _, eerr := callFn(baseURL, "erase", "", t.slot); eerr == nil {
					pk.mu.Lock()
					if t.slot >= 0 && t.slot < len(pk.slots) {
						pk.slots[t.slot].key = ""
					}
					pk.saveIndexLocked()
					pk.mu.Unlock()
				}
			}
			continue
		}
		file := parkFileName(t.key)
		full, ok := confineSlotPath(slotsDir, file)
		if !ok {
			continue
		}
		n, err := callFn(baseURL, "save", file, t.slot)
		if err == nil && n >= minParkTokens {
			var sz int64
			if st, serr := os.Lstat(full); serr == nil && st.Mode().IsRegular() {
				sz = st.Size()
			}
			now := time.Now()
			_ = os.Chtimes(full, now, now)
			pk.mu.Lock()
			pk.parked[t.key] = &parkedEntry{
				Key:     t.key,
				File:    file,
				Tokens:  n,
				Bytes:   sz,
				LastUse: now,
			}
			pk.evictLocked()
			pk.saveIndexLocked()
			pk.mu.Unlock()
			parked++
			tokens += n
			if logf != nil {
				logf("kv-tier %s: pre-parked idle context %s from slot %d (%d tokens, %.1f MiB)", mind, t.key, t.slot, n, float64(sz)/(1<<20))
			}
			if erase {
				if _, eerr := callFn(baseURL, "erase", "", t.slot); eerr == nil {
					pk.mu.Lock()
					if t.slot >= 0 && t.slot < len(pk.slots) {
						pk.slots[t.slot].key = ""
					}
					pk.saveIndexLocked()
					pk.mu.Unlock()
				}
			}
		} else {
			safeRemoveSlotFile(slotsDir, file)
		}
	}
	return parked, tokens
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
		if full, ok := confineSlotPath(pk.slotsDir, ent.File); ok {
			if st, serr := os.Lstat(full); serr == nil && st.Mode().IsRegular() && st.Size() > 0 {
				toks := ent.Tokens
				ent.LastUse = time.Now()
				pk.mu.Unlock()
				return toks, nil
			}
		}
	}
	callFn := pk.slotCall
	baseURL := pk.baseURL
	slotsDir := pk.slotsDir
	pk.mu.Unlock()

	f := seedFileName(seedKey)
	full, ok := confineSlotPath(slotsDir, f)
	if !ok {
		return 0, fmt.Errorf("seed path %q not confined to slots dir", f)
	}
	n, err := callFn(baseURL, "save", f, slot)
	if err != nil {
		return 0, err
	}
	if n < minSeedTokens {
		safeRemoveSlotFile(slotsDir, f)
		return n, nil
	}
	var sz int64
	if st, serr := os.Lstat(full); serr == nil && st.Mode().IsRegular() {
		sz = st.Size()
	}
	nowSave := time.Now()
	_ = os.Chtimes(full, nowSave, nowSave)
	pk.mu.Lock()
	pk.parked[seedKey] = &parkedEntry{
		Key:     seedKey,
		File:    f,
		Tokens:  n,
		Bytes:   sz,
		Seed:    true,
		LastUse: nowSave,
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
	tokensFn := pk.slotTokens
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
	// Never overwrite an immutable seed entry with a mutable conversation snapshot,
	// and skip blocking disk saves for small contexts (< minParkTokens) that are
	// faster to re-prefill than to serialize to disk.
	didParkOld := false
	if oldKey != "" && oldKey != key && !oldIsSeed && pk.maxBytes > 0 {
		if toks, skip := shouldSkipSmallPark(tokensFn, baseURL, chosen); skip {
			if logf != nil && toks > 0 {
				logf("mind %s: skip parking small context %s from slot %d (%d < %d tokens)", mind, oldKey, chosen, toks, minParkTokens)
			}
		} else {
			oldFile := parkFileName(oldKey)
			if full, ok := confineSlotPath(slotsDir, oldFile); ok {
				n, err := callFn(baseURL, "save", oldFile, chosen)
				if err == nil && n >= minParkTokens {
					var sz int64
					if st, serr := os.Lstat(full); serr == nil && st.Mode().IsRegular() {
						sz = st.Size()
					}
					nowSave := time.Now()
					_ = os.Chtimes(full, nowSave, nowSave)
					pk.mu.Lock()
					pk.parked[oldKey] = &parkedEntry{
						Key:     oldKey,
						File:    oldFile,
						Tokens:  n,
						Bytes:   sz,
						LastUse: nowSave,
					}
					pk.evictLocked()
					pk.saveIndexLocked()
					pk.mu.Unlock()
					didParkOld = true
					if logf != nil {
						logf("mind %s: parked context %s from slot %d (%d tokens, %.1f MiB)", mind, oldKey, chosen, n, float64(sz)/(1<<20))
					}
				} else {
					safeRemoveSlotFile(slotsDir, oldFile)
				}
			}
		}
	}

	// Step B: Restore the incoming context's parked KV snapshot (or fork from its
	// immutable seed prefix) if available.
	restored := false
	if restoreEnt != nil {
		if full, ok := confineSlotPath(slotsDir, restoreEnt.File); ok {
			if n, err := callFn(baseURL, "restore", restoreEnt.File, chosen); err == nil && n > 0 {
				restored = true
				nowTouch := time.Now()
				_ = os.Chtimes(full, nowTouch, nowTouch)
				pk.mu.Lock()
				if cur := pk.parked[restoreEnt.Key]; cur != nil {
					cur.LastUse = nowTouch
					pk.saveIndexLocked()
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
	if pk.maxBytes <= 0 && pk.maxFiles <= 0 {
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
	overBytes := pk.maxBytes > 0 && total > pk.maxBytes
	overFiles := pk.maxFiles > 0 && len(pk.parked) > pk.maxFiles
	if !overBytes && !overFiles {
		return
	}
	sortEntries := func(list []*parkedEntry) {
		sort.Slice(list, func(i, j int) bool {
			if !list[i].LastUse.Equal(list[j].LastUse) {
				return list[i].LastUse.Before(list[j].LastUse)
			}
			return list[i].Key < list[j].Key
		})
	}
	sortEntries(normal)
	sortEntries(seeds)
	// Evict mutable parked snapshots first; only evict immutable seeds if seeds
	// alone exceed the byte or file budget.
	for _, group := range [][]*parkedEntry{normal, seeds} {
		for _, e := range group {
			if (pk.maxBytes <= 0 || total <= pk.maxBytes) && (pk.maxFiles <= 0 || len(pk.parked) <= pk.maxFiles) {
				return
			}
			safeRemoveSlotFile(pk.slotsDir, e.File)
			delete(pk.parked, e.Key)
			total -= e.Bytes
		}
	}
}
