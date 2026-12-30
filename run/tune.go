package run

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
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
	Key                 TuneKey   `json:"key"`
	Runner              string    `json:"runner,omitempty"` // llama | basalt | tempest
	Winner              string    `json:"winner,omitempty"`
	SplitMode           string    `json:"split_mode,omitempty"`
	UBatch              int       `json:"ubatch,omitempty"`
	Threads             int       `json:"threads,omitempty"`
	KVType              string    `json:"kv_type,omitempty"`
	MoECacheMiB         int       `json:"moe_cache_mib,omitempty"`
	MoECacheCPUShare    *float64  `json:"moe_cache_cpu_share,omitempty"`
	LayeredPrefill      *bool     `json:"layered_prefill,omitempty"`
	SpecType            string    `json:"spec_type,omitempty"`
	SpecDraftModel      string    `json:"spec_draft_model,omitempty"`
	SpecDraftNMax       int       `json:"spec_draft_n_max,omitempty"`
	AltKV               string    `json:"alt_kv,omitempty"`
	AltDrafter          string    `json:"alt_drafter,omitempty"`
	AltKVResident       string    `json:"alt_kv_resident,omitempty"`
	PromptTokens        int       `json:"prompt_tokens,omitempty"`
	Env                 []string  `json:"env,omitempty"`
	PrefillTokS         float64   `json:"prefill_tok_s,omitempty"`
	DecodeTokS          float64   `json:"decode_tok_s,omitempty"`
	BaselinePrefillTokS float64   `json:"baseline_prefill_tok_s,omitempty"`
	BaselineTokS        float64   `json:"baseline_tok_s,omitempty"`
	SpeedupPct          float64   `json:"speedup_pct,omitempty"`
	PrefillSpeedupPct   float64   `json:"prefill_speedup_pct,omitempty"`
	WallSpeedupPct      float64   `json:"wall_speedup_pct,omitempty"`
	ProbeDigest         string    `json:"probe_digest,omitempty"`
	BWEffPct            float64   `json:"bw_eff_pct,omitempty"`
	PeakVRAMMiB         int       `json:"peak_vram_mib,omitempty"`
	LoadFailed          bool      `json:"load_failed,omitempty"`
	TunedAt             time.Time `json:"tuned_at"`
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

// applyTuneEnv overlays tuned environment variables onto env unless already explicitly set in explicitEnv.
func applyTuneEnv(env, tunedEnv, explicitEnv []string) []string {
	for _, kv := range tunedEnv {
		k, v, ok := strings.Cut(kv, "=")
		if ok && !hasEnvKey(explicitEnv, k) {
			env = withEnvOverride(env, k, v)
		}
	}
	return env
}

// applyMainLlamaTune overlays every tuned llama-server knob from tuned onto args and shape
// unless already explicitly set in explicitArgs. Shared across main-server launches so no tuned
// knob goes dead.
func applyMainLlamaTune(args []string, shape *fit.Shape, tuned TuneEntry, help *Help, headroomMiB int, explicitArgs []string) []string {
	var known map[string]bool
	if help != nil {
		known = help.Flags
	}
	explicitHas := func(flag string) bool {
		for _, g := range group(explicitArgs) {
			if sameFlagName(g[0], flag, help) {
				return true
			}
		}
		return false
	}
	if tuned.UBatch > 0 && !explicitHas("-ub") {
		args = withUBatch(args, tuned.UBatch, known)
	}
	if tuned.Threads > 0 && !explicitHas("-t") && (known == nil || has(known, "-t", "--threads")) {
		args = mergeMindArgs(args, []string{"-t", strconv.Itoa(tuned.Threads)}, help)
	}
	if tuned.LayeredPrefill != nil && known != nil && !explicitHas("--layered-prefill") && !explicitHas("--no-layered-prefill") {
		if *tuned.LayeredPrefill && known["--layered-prefill"] {
			args = mergeMindArgs(args, []string{"--layered-prefill"}, help)
		} else if !*tuned.LayeredPrefill && known["--no-layered-prefill"] {
			args = mergeMindArgs(args, []string{"--no-layered-prefill"}, help)
		}
	}
	effSplit := effectiveSplitMode(args, help)
	effNCpuMoe := effectiveNCpuMoe(args, help)
	if effNCpuMoe == 0 && shape != nil {
		effNCpuMoe = shape.NCpuMoe
	}
	if tuned.MoECacheMiB != 0 && effNCpuMoe > 0 && effSplit != "tensor" && !explicitHas("--moe-cache-mib") && (known != nil && known["--moe-cache-mib"]) {
		if tuned.MoECacheMiB < 0 {
			args = mergeMindArgs(args, []string{"--moe-cache-mib", "0"}, help)
			if shape != nil {
				shape.MoeCacheMiB = 0
			}
		} else if mc := moeCacheArgs(tuned.MoECacheMiB, effNCpuMoe, effSplit, headroomMiB, known); len(mc) > 0 {
			args = mergeMindArgs(args, mc, help)
			if shape != nil {
				shape.MoeCacheMiB = activeIntFlag(args, "--moe-cache-mib", "--moe-cache-mib")
			}
		}
	}
	if tuned.MoECacheCPUShare != nil && effNCpuMoe > 0 && effSplit != "tensor" && !explicitHas("--moe-cache-cpu-share") && (known != nil && known["--moe-cache-cpu-share"]) {
		if cacheMiB := activeIntFlag(args, "--moe-cache-mib", "--moe-cache-mib"); cacheMiB > 0 {
			args = withMoECacheCPUShare(args, *tuned.MoECacheCPUShare, help)
			if shape != nil {
				shape.MoeCacheCPUShare = *tuned.MoECacheCPUShare
			}
		}
	}
	if tuned.SpecType != "" && !explicitHas("--spec-type") && helpSupportsSpecType(help, tuned.SpecType) {
		okSpec := true
		extra := []string{"--spec-type", tuned.SpecType}
		if tuned.SpecDraftModel != "" {
			if _, err := os.Stat(tuned.SpecDraftModel); err == nil && helpSupportsDraftModel(help) {
				extra = append(extra, "--spec-draft-model", tuned.SpecDraftModel)
			} else {
				okSpec = false
			}
		}
		if okSpec {
			if tuned.SpecDraftNMax > 0 && (help == nil || help.Has("--spec-draft-n-max")) {
				extra = append(extra, "--spec-draft-n-max", fmt.Sprint(tuned.SpecDraftNMax))
			}
			args = mergeMindArgs(args, extra, help)
		}
	}
	return args
}

// applyAltTuneEntry overlays tuned basalt / tempest knobs (--kv, --drafter, --kv-resident) onto
// already-built alt-backend args unless explicitly overridden by extraArgs or incompatible with
// the binary's --help or pack architecture.
func applyAltTuneEntry(args []string, kind RunnerKind, modelPath string, tuned TuneEntry, extraArgs []string, h *AltHelp) []string {
	hasFlagIn := func(list []string, target string) bool {
		t := normFlag(target)
		for _, tok := range list {
			n := normFlag(tok)
			if k := strings.Index(n, "="); k >= 0 {
				n = n[:k]
			}
			if n == t {
				return true
			}
		}
		return false
	}
	setAltFlag := func(in []string, flag, val string) []string {
		t := normFlag(flag)
		out := make([]string, 0, len(in)+2)
		for i := 0; i < len(in); i++ {
			tok := normFlag(in[i])
			if k := strings.Index(tok, "="); k >= 0 {
				if tok[:k] == t {
					continue
				}
			} else if tok == t {
				if i+1 < len(in) && !strings.HasPrefix(in[i+1], "-") {
					i++
				}
				continue
			}
			out = append(out, in[i])
		}
		return append(out, flag, val)
	}

	packArch := readBasaltPackArch(modelPath)
	if tuned.AltKV != "" && !hasFlagIn(extraArgs, "--kv") && (h == nil || h.Has("--kv")) {
		args = setAltFlag(args, "--kv", tuned.AltKV)
	}
	if tuned.AltDrafter != "" && !hasFlagIn(extraArgs, "--drafter") && (h == nil || h.Has("--drafter")) {
		args = setAltFlag(args, "--drafter", tuned.AltDrafter)
	}
	if tuned.AltKVResident != "" && !hasFlagIn(extraArgs, "--kv-resident") && (h == nil || h.Has("--kv-resident")) {
		if !(kind == RunnerBasalt && strings.EqualFold(tuned.AltKVResident, "auto") && (strings.Contains(packArch, "qwen4") || strings.Contains(packArch, "mistral5"))) {
			args = setAltFlag(args, "--kv-resident", tuned.AltKVResident)
		}
	}
	return args
}
