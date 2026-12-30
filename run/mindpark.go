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

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/lifecycle"
)

// ContextKeyHeader identifies a logical working context so easyEngine can keep its slot warm in
// VRAM and transparently park/restore KV snapshots when all slots are occupied or under pressure.
const (
	ContextKeyHeader   = "X-Context-Key"
	ContextStateHeader = "X-Easy-Context-State"
)

const (
	defaultParkMaxBytes = 4 << 30 // 4 GiB default bounded LRU cap per cache dir (matches settings.DefaultSlotCacheMaxMiB)
	minParkTokens       = 256     // skip saving tiny/empty slots
)

type parkSlot struct {
	busy    bool
	key     string
	lastUse time.Time
}

type parkedEntry struct {
	key     string
	file    string
	tokens  int
	bytes   int64
	lastUse time.Time
}

type parkedEntryDisk struct {
	Key     string    `json:"key"`
	File    string    `json:"file"`
	Tokens  int       `json:"tokens"`
	Bytes   int64     `json:"bytes"`
	LastUse time.Time `json:"last_use"`
}

type parkIndexDisk struct {
	ModelPath string            `json:"model_path"`
	KVType    string            `json:"kv_type"`
	Entries   []parkedEntryDisk `json:"entries"`
}

type mindPark struct {
	mu        sync.Mutex
	modelPath string
	kvType    string
	slotsDir  string
	baseURL   string
	maxBytes  int64
	maxFiles  int
	slots     []parkSlot
	parked    map[string]*parkedEntry
	// slotCall overrides slotCallMind in deterministic unit tests.
	slotCall func(url, action, file string, slot int) (int, error)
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
	_ = os.MkdirAll(slotsDir, 0o700)
	pk := &mindPark{
		modelPath: m.Path,
		kvType:    m.Shape.KVType,
		slotsDir:  slotsDir,
		baseURL:   fmt.Sprintf("http://127.0.0.1:%d", m.Port),
		maxBytes:  maxBytes,
		maxFiles:  maxFiles,
		slots:     make([]parkSlot, n),
		parked:    map[string]*parkedEntry{},
		slotCall:  slotCallMind,
	}
	pk.rehydrateFromDisk()
	return pk
}

// rehydrateFromDisk loads compatible parked X-Context-Key entries from park-index.json (so
// parked sessions survive shrink/reshape/yield restarts) and cleans stale or orphan park-*.bin
// files safely within slotsDir.
func (pk *mindPark) rehydrateFromDisk() {
	if !realDir(pk.slotsDir) {
		return
	}
	idxPath := filepath.Join(pk.slotsDir, parkIndexFile)
	keep := map[string]bool{}
	if pk.maxBytes > 0 {
		if b, err := os.ReadFile(idxPath); err == nil {
			var idx parkIndexDisk
			if json.Unmarshal(b, &idx) == nil && idx.ModelPath == pk.modelPath && idx.KVType == pk.kvType {
				for _, e := range idx.Entries {
					if e.Key == "" || !parkFileRe.MatchString(e.File) {
						continue
					}
					full, ok := confineSlotPath(pk.slotsDir, e.File)
					if !ok {
						continue
					}
					fi, err := os.Lstat(full)
					if err != nil || !fi.Mode().IsRegular() {
						continue
					}
					lu := e.LastUse
					if lu.IsZero() {
						lu = fi.ModTime()
					}
					pk.parked[e.Key] = &parkedEntry{
						key:     e.Key,
						file:    e.File,
						tokens:  e.Tokens,
						bytes:   fi.Size(),
						lastUse: lu,
					}
					keep[e.File] = true
				}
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
			if parkFileRe.MatchString(name) && !keep[name] {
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
	if len(pk.parked) == 0 {
		_ = os.Remove(idxPath)
		return
	}
	idx := parkIndexDisk{
		ModelPath: pk.modelPath,
		KVType:    pk.kvType,
		Entries:   make([]parkedEntryDisk, 0, len(pk.parked)),
	}
	for _, e := range pk.parked {
		idx.Entries = append(idx.Entries, parkedEntryDisk{
			Key:     e.key,
			File:    e.file,
			Tokens:  e.tokens,
			Bytes:   e.bytes,
			LastUse: e.lastUse,
		})
	}
	sort.Slice(idx.Entries, func(i, j int) bool {
		return idx.Entries[i].Key < idx.Entries[j].Key
	})
	if b, err := json.MarshalIndent(idx, "", "  "); err == nil {
		_ = lifecycle.WriteFileAtomic(idxPath, b, 0o600)
	}
}

func parkFileName(key string) string {
	sum := sha256.Sum256([]byte(key))
	return "park-" + hex.EncodeToString(sum[:8]) + ".bin"
}

// MindPrepareContext assigns a server slot for logical context key on mind,
// hitting warm VRAM when already resident, or parking the LRU idle slot and
// restoring key's snapshot when all slots are occupied by other contexts.
// Must be called after MindAdmit has granted a slot turn (step-boundary flip-flop).
func (s *Supervisor) MindPrepareContext(ctx context.Context, mind, key string, askedSlot int) (slot int, state string, release func()) {
	key = strings.TrimSpace(key)
	if key == "" {
		return -1, "", func() {}
	}
	s.minds.mu.Lock()
	mr := s.minds.m[mind]
	if mr == nil || mr.Phase != "ready" || (mr.Backend != "" && mr.Backend != string(RunnerLlama)) {
		s.minds.mu.Unlock()
		return -1, "", func() {}
	}
	if mr.park == nil {
		dir := s.mindSlots(mind)
		enabled, maxBytes, maxFiles, _ := s.effectiveKVTierBudget(dir)
		if !enabled {
			maxBytes, maxFiles = 0, 0
		}
		mr.park = newMindParkWith(mr.Mind, dir, maxBytes, maxFiles)
	}
	pk := mr.park
	s.minds.mu.Unlock()
	return pk.prepare(ctx, key, askedSlot, s.logf, mind)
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
	return pk.prepare(ctx, key, askedSlot, s.logf, "main")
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
			pk.slots[i].busy = true
			todo = append(todo, target{slot: i, key: pk.slots[i].key})
		}
	}
	callFn := pk.slotCall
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
				key:     t.key,
				file:    file,
				tokens:  n,
				bytes:   sz,
				lastUse: now,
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
					pk.mu.Unlock()
				}
			}
		} else {
			safeRemoveSlotFile(slotsDir, file)
		}
	}
	return parked, tokens
}

func (pk *mindPark) prepare(_ context.Context, key string, askedSlot int, logf func(string, ...any), mind string) (int, string, func()) {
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
		// 3. Otherwise evict the least-recently-used idle slot (park its KV first).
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
	restoreEnt := pk.parked[key]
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
	didParkOld := false
	if oldKey != "" && oldKey != key && pk.maxBytes > 0 {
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
					key:     oldKey,
					file:    oldFile,
					tokens:  n,
					bytes:   sz,
					lastUse: nowSave,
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

	// Step B: Restore the incoming context's parked KV snapshot if available.
	restored := false
	if restoreEnt != nil {
		if full, ok := confineSlotPath(slotsDir, restoreEnt.file); ok {
			if n, err := callFn(baseURL, "restore", restoreEnt.file, chosen); err == nil && n > 0 {
				restored = true
				nowTouch := time.Now()
				_ = os.Chtimes(full, nowTouch, nowTouch)
				pk.mu.Lock()
				if cur := pk.parked[key]; cur != nil {
					cur.lastUse = nowTouch
					pk.saveIndexLocked()
				}
				pk.mu.Unlock()
				if logf != nil {
					logf("mind %s: restored context %s into slot %d (%d tokens)", mind, key, chosen, n)
				}
			}
		}
	}

	pk.mu.Lock()
	pk.slots[chosen].key = key
	pk.slots[chosen].lastUse = time.Now()
	pk.mu.Unlock()

	switch {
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
	list := make([]*parkedEntry, 0, len(pk.parked))
	for _, e := range pk.parked {
		total += e.bytes
		list = append(list, e)
	}
	overBytes := pk.maxBytes > 0 && total > pk.maxBytes
	overFiles := pk.maxFiles > 0 && len(pk.parked) > pk.maxFiles
	if !overBytes && !overFiles {
		return
	}
	sort.Slice(list, func(i, j int) bool {
		if !list[i].lastUse.Equal(list[j].lastUse) {
			return list[i].lastUse.Before(list[j].lastUse)
		}
		return list[i].key < list[j].key
	})
	for _, e := range list {
		if (pk.maxBytes <= 0 || total <= pk.maxBytes) && (pk.maxFiles <= 0 || len(pk.parked) <= pk.maxFiles) {
			break
		}
		safeRemoveSlotFile(pk.slotsDir, e.file)
		delete(pk.parked, e.key)
		total -= e.bytes
	}
}
