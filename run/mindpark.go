package run

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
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
	ContextKeyHeader   = "X-Context-Key"
	ContextStateHeader = "X-Easy-Context-State"
)

const (
	defaultParkMaxBytes = 12 << 30 // 12 GiB bounded LRU cap per mind
	minParkTokens       = 256      // skip saving tiny/empty slots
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

type mindPark struct {
	mu        sync.Mutex
	modelPath string
	kvType    string
	slotsDir  string
	baseURL   string
	maxBytes  int64
	slots     []parkSlot
	parked    map[string]*parkedEntry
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
	// Clean any leftover parked snapshots from an earlier process run so disk
	// space is never leaked across restarts.
	if matches, err := filepath.Glob(filepath.Join(slotsDir, "park-*.bin")); err == nil {
		for _, p := range matches {
			_ = os.Remove(p)
		}
	}
	return &mindPark{
		modelPath: m.Path,
		kvType:    m.Shape.KVType,
		slotsDir:  slotsDir,
		baseURL:   fmt.Sprintf("http://127.0.0.1:%d", m.Port),
		maxBytes:  maxBytes,
		slots:     make([]parkSlot, n),
		parked:    map[string]*parkedEntry{},
		slotCall:  slotCallMind,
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
	if mr == nil || mr.Phase != "ready" {
		s.minds.mu.Unlock()
		return -1, "", func() {}
	}
	if mr.park == nil {
		mr.park = newMindPark(mr.Mind, s.mindSlots(mind), computeParkBudget(s.mindSlots(mind)))
	}
	pk := mr.park
	s.minds.mu.Unlock()
	return pk.prepare(ctx, key, askedSlot, s.logf, mind)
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
		n, err := callFn(baseURL, "save", oldFile, chosen)
		if err == nil && n >= minParkTokens {
			var sz int64
			if st, serr := os.Stat(filepath.Join(slotsDir, oldFile)); serr == nil {
				sz = st.Size()
			}
			pk.mu.Lock()
			pk.parked[oldKey] = &parkedEntry{
				key:     oldKey,
				file:    oldFile,
				tokens:  n,
				bytes:   sz,
				lastUse: time.Now(),
			}
			pk.evictLocked()
			pk.mu.Unlock()
			didParkOld = true
			if logf != nil {
				logf("mind %s: parked context %s from slot %d (%d tokens, %.1f MiB)", mind, oldKey, chosen, n, float64(sz)/(1<<20))
			}
		} else {
			_ = os.Remove(filepath.Join(slotsDir, oldFile))
		}
	}

	// Step B: Restore the incoming context's parked KV snapshot if available.
	restored := false
	if restoreEnt != nil {
		if n, err := callFn(baseURL, "restore", restoreEnt.file, chosen); err == nil && n > 0 {
			restored = true
			pk.mu.Lock()
			if cur := pk.parked[key]; cur != nil {
				cur.lastUse = time.Now()
			}
			pk.mu.Unlock()
			if logf != nil {
				logf("mind %s: restored context %s into slot %d (%d tokens)", mind, key, chosen, n)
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
	if pk.maxBytes <= 0 {
		return
	}
	var total int64
	list := make([]*parkedEntry, 0, len(pk.parked))
	for _, e := range pk.parked {
		total += e.bytes
		list = append(list, e)
	}
	if total <= pk.maxBytes {
		return
	}
	sort.Slice(list, func(i, j int) bool {
		return list[i].lastUse.Before(list[j].lastUse)
	})
	for _, e := range list {
		if total <= pk.maxBytes {
			break
		}
		_ = os.Remove(filepath.Join(pk.slotsDir, e.file))
		delete(pk.parked, e.key)
		total -= e.bytes
	}
}
