package run

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// TuneKey identifies the exact hardware topology + backend + model workload a tuned profile covers.
type TuneKey struct {
	TopoFingerprint string `json:"topo_fingerprint"`
	BackendTag      string `json:"backend_tag"`
	ModelKey        string `json:"model_key"`
}

func (k TuneKey) String() string {
	return strings.TrimSpace(k.TopoFingerprint) + "|" + strings.TrimSpace(k.BackendTag) + "|" + strings.TrimSpace(k.ModelKey)
}

// TuneEntry records the empirically fastest stable launch parameters discovered for a TuneKey.
type TuneEntry struct {
	Key            TuneKey   `json:"key"`
	Winner         string    `json:"winner,omitempty"`
	SplitMode      string    `json:"split_mode,omitempty"`
	UBatch         int       `json:"ubatch,omitempty"`
	KVType         string    `json:"kv_type,omitempty"`
	MoECacheMiB    int       `json:"moe_cache_mib,omitempty"`
	LayeredPrefill *bool     `json:"layered_prefill,omitempty"`
	Env            []string  `json:"env,omitempty"`
	PrefillTokS    float64   `json:"prefill_tok_s,omitempty"`
	DecodeTokS     float64   `json:"decode_tok_s,omitempty"`
	BaselineTokS   float64   `json:"baseline_tok_s,omitempty"`
	SpeedupPct     float64   `json:"speedup_pct,omitempty"`
	ProbeDigest    string    `json:"probe_digest,omitempty"`
	BWEffPct       float64   `json:"bw_eff_pct,omitempty"`
	PeakVRAMMiB    int       `json:"peak_vram_mib,omitempty"`
	LoadFailed     bool      `json:"load_failed,omitempty"`
	TunedAt        time.Time `json:"tuned_at"`
}

// TuneStore persists per-(topology, backend, model) measured winners in <dataDir>/tune.json.
type TuneStore struct {
	mu      sync.RWMutex
	path    string
	entries map[string]TuneEntry
}

// LoadTuneStore loads tune.json from dataDir (returning an empty store if missing or unreadable).
func LoadTuneStore(dataDir string) *TuneStore {
	st := &TuneStore{
		path:    filepath.Join(dataDir, "tune.json"),
		entries: map[string]TuneEntry{},
	}
	b, err := os.ReadFile(st.path)
	if err != nil {
		return st
	}
	var disk struct {
		Entries []TuneEntry `json:"entries"`
	}
	if json.Unmarshal(b, &disk) == nil {
		for _, e := range disk.Entries {
			if k := e.Key.String(); k != "||" {
				st.entries[k] = e
			}
		}
	}
	return st
}

// Lookup returns the saved TuneEntry for key when present and not latched as LoadFailed.
func (st *TuneStore) Lookup(key TuneKey) (TuneEntry, bool) {
	if st == nil {
		return TuneEntry{}, false
	}
	st.mu.RLock()
	defer st.mu.RUnlock()
	e, ok := st.entries[key.String()]
	if !ok || e.LoadFailed {
		return TuneEntry{}, false
	}
	return e, true
}

// MarkLoadFailed latches LoadFailed=true for key in tune.json so a tuned profile that failed
// during startup is never re-applied until re-tuned or reset.
func (st *TuneStore) MarkLoadFailed(key TuneKey) error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	k := key.String()
	e, ok := st.entries[k]
	if !ok {
		return nil
	}
	e.LoadFailed = true
	st.entries[k] = e
	return st.saveLocked()
}

// Delete removes one key from tune.json.
func (st *TuneStore) Delete(key TuneKey) error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	delete(st.entries, key.String())
	return st.saveLocked()
}

// Reset clears every entry from tune.json.
func (st *TuneStore) Reset() error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	st.entries = map[string]TuneEntry{}
	return st.saveLocked()
}

// Record stores e and atomically writes tune.json.
func (st *TuneStore) Record(e TuneEntry) error {
	if st == nil {
		return nil
	}
	if e.TunedAt.IsZero() {
		e.TunedAt = time.Now().UTC()
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.entries == nil {
		st.entries = map[string]TuneEntry{}
	}
	st.entries[e.Key.String()] = e
	return st.saveLocked()
}

// All returns a snapshot of every persisted TuneEntry.
func (st *TuneStore) All() []TuneEntry {
	if st == nil {
		return nil
	}
	st.mu.RLock()
	defer st.mu.RUnlock()
	out := make([]TuneEntry, 0, len(st.entries))
	for _, e := range st.entries {
		out = append(out, e)
	}
	return out
}

func (st *TuneStore) saveLocked() error {
	if st.path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(st.path), 0o755); err != nil {
		return err
	}
	list := make([]TuneEntry, 0, len(st.entries))
	for _, e := range st.entries {
		list = append(list, e)
	}
	b, err := json.MarshalIndent(struct {
		Version int         `json:"version"`
		Entries []TuneEntry `json:"entries"`
	}{Version: 1, Entries: list}, "", "  ")
	if err != nil {
		return err
	}
	tmp := st.path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, st.path)
}
