package run

import (
	"context"
	"math"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
)

var helpCache sync.Map // bin path -> *Help (a help that could not be read is not kept: read again next time)

var flagRe = regexp.MustCompile(`(?:^|[\s,\[|(])(--?[A-Za-z][A-Za-z0-9_-]*)`)

// helpOf runs `llama-server --help` once per binary and parses it. nil means the
// help could not be read (keep every flag); that is not kept, so the next launch reads it again.
func helpOf(bin string, env []string) *Help {
	if v, ok := helpCache.Load(bin); ok {
		h, _ := v.(*Help)
		return h
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "--help")
	cmd.Dir = filepath.Dir(bin)
	cmd.Env = llamaEnv(bin, env)
	out, _ := cmd.CombinedOutput()
	var h *Help
	if len(out) > 0 {
		h = ParseHelp(string(out))
	}
	if h != nil {
		helpCache.Store(bin, h)
	}
	return h
}

// knownFlags returns the flag names the binary's help mentions. nil means the
// help could not be read (keep every flag).
func knownFlags(bin string, env []string) map[string]bool {
	h := helpOf(bin, env)
	if h == nil {
		return nil
	}
	return h.Flags
}

func has(known map[string]bool, names ...string) bool {
	if known == nil {
		return true
	}
	for _, n := range names {
		if known[n] {
			return true
		}
	}
	return false
}

// group turns a flat arg list into flag groups ("-c","4096" stays together).
func group(args []string) [][]string {
	var out [][]string
	for i := 0; i < len(args); i++ {
		g := []string{args[i]}
		if i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
			g = append(g, args[i+1])
			i++
		}
		out = append(out, g)
	}
	return out
}

// BuildArgs is the llama-server command line (after the binary) for a shape.
// Flags the pinned release does not know are dropped and reported.
// official, when set, becomes llama-server's own sampling defaults (--temp, --top-k, ...), so a
// client that sends no sampler fields gets the model's vendor values.
func BuildArgs(model string, shape fit.Shape, host string, port int, alias string, known map[string]bool, official *catalog.SamplerProfile) (args, dropped []string) {
	args = []string{"-m", model}
	required := map[string]bool{"-ngl": true, "-np": true, "-c": true}
	for _, g := range group(fit.Args(shape)) {
		if required[g[0]] || has(known, g[0], longName(g[0])) {
			args = append(args, g...)
		} else {
			dropped = append(dropped, g[0])
		}
	}
	batchSize := 4096
	if shape.CtxPerSlot > 0 && shape.CtxPerSlot < batchSize {
		batchSize = max(512, shape.CtxPerSlot)
	}
	fixed := [][]string{
		{"--no-kv-unified"}, {"-fa", "on"}, {"--jinja"}, {"--reasoning", "off"}, {"--cache-reuse", "256"},
		{"--metrics"}, {"--slots"},
	}
	for _, g := range fixed {
		switch g[0] {
		case "--no-kv-unified":
			// Independent slots: each gets exactly ctx_per_slot. llama-server's switch is the bare
			// --no-kv-unified (-no-kvu); "--kv-unified off" would turn unified KV ON and leave a stray arg.
			if has(known, "--no-kv-unified", "-no-kvu") {
				args = append(args, "--no-kv-unified")
			} else {
				dropped = append(dropped, g[0])
			}
		case "--reasoning":
			// Game lines are short: thinking would eat the whole token budget and leave an empty reply.
			// A client that wants it can still ask per request.
			if has(known, "--reasoning", "-rea") {
				args = append(args, g...)
			} else {
				dropped = append(dropped, g[0])
			}
		case "-fa":
			if has(known, "-fa", "--flash-attn") {
				args = append(args, g...)
			} else {
				dropped = append(dropped, g[0])
			}
		default:
			if has(known, g[0]) {
				args = append(args, g...)
			} else {
				dropped = append(dropped, g[0])
			}
		}
	}
	// Performance defaults: emitted whenever the build supports them, silently omitted otherwise
	// (never reported as dropped warnings on older or stock builds).
	if has(known, "-b", "--batch-size") {
		args = append(args, "-b", strconv.Itoa(batchSize))
	}
	if has(known, "-ub", "--ubatch-size") {
		args = append(args, "-ub", "512")
	}
	if known != nil && known["--layered-prefill"] {
		args = append(args, "--layered-prefill")
	}
	if official != nil {
		sa, sd := SamplerArgs(*official, known)
		args = append(args, sa...)
		dropped = append(dropped, sd...)
	}
	args = append(args, "--host", host, "--port", strconv.Itoa(port))
	if has(known, "-a", "--alias") {
		args = append(args, "-a", alias)
	} else {
		dropped = append(dropped, "-a")
	}
	return
}

func longName(f string) string {
	switch f {
	case "-ctk":
		return "--cache-type-k"
	case "-ctv":
		return "--cache-type-v"
	case "-ot":
		return "--override-tensor"
	}
	return f
}

// helpSupportsTensorSplit reports whether llama-server's --split-mode accepts "tensor".
func helpSupportsTensorSplit(h *Help) bool {
	if h == nil {
		return false
	}
	for _, key := range []string{"--split-mode", "-sm"} {
		if strings.Contains(strings.ToLower(h.Placeholder[key]), "tensor") {
			return true
		}
	}
	return false
}

// helpSupportsSpecType reports whether llama-server's --help advertises --spec-type and accepts
// specType (such as "draft-dflash2", "draft-dflash", "draft-dspark", "draft-eagle3", "draft-mtp").
// When h is nil (help unreadable), it returns true so callers do not needlessly block valid runs.
func helpSupportsSpecType(h *Help, specType string) bool {
	if h == nil {
		return true
	}
	if !h.Has("--spec-type") {
		return false
	}
	want := strings.ToLower(strings.TrimSpace(specType))
	if want == "" {
		return false
	}
	ph := strings.ToLower(strings.TrimSpace(h.Placeholder["--spec-type"]))
	if ph == "" || !strings.Contains(ph, ",") {
		// Generic placeholder (e.g. "TYPE") without enumerated choices: accept.
		return true
	}
	ph = strings.Trim(ph, "{}[]<>()")
	for _, part := range strings.Split(ph, ",") {
		if strings.TrimSpace(part) == want {
			return true
		}
	}
	return false
}

// helpSupportsDraftModel reports whether llama-server's --help advertises --spec-draft-model
// (or its legacy aliases -md / --model-draft).
func helpSupportsDraftModel(h *Help) bool {
	if h == nil {
		return true
	}
	return h.Has("--spec-draft-model", "-md", "--model-draft")
}

// balancedCardShares reports whether multi-GPU card budgets are balanced enough for
// --split-mode tensor (which shards tensors evenly across devices rather than by --tensor-split).
func balancedCardShares(cards []fit.CardShare) bool {
	if len(cards) <= 1 {
		return false
	}
	minS, maxS := cards[0].Share, cards[0].Share
	for _, c := range cards[1:] {
		if c.Share < minS {
			minS = c.Share
		}
		if c.Share > maxS {
			maxS = c.Share
		}
	}
	return minS > 0 && maxS > 0 && minS/maxS >= 0.80
}

// mindCardArgs renders the card-placement flags for a mind. Multi-GPU balanced splits default
// to --split-mode tensor whenever the llama-server build supports it; asymmetric cards or older
// builds fall back to fit.CardsArgs's --split-mode layer --tensor-split.
func mindCardArgs(shape fit.CardsShape, h *Help) []string {
	return mindCardArgsFor(shape, h, "", GPUFamilyOther, false)
}

// mindCardArgsFor renders card-placement flags honoring an optional explicit splitMode
// ("", "auto", "layer", or "tensor") and per-architecture defaults (e.g., layer split for MoE on sm_60).
func mindCardArgsFor(shape fit.CardsShape, h *Help, splitMode string, fam GPUFamily, moe bool) []string {
	return mindCardArgsWithPolicy(shape, h, splitMode, PreferLayerSplit(fam, moe))
}

// mindCardArgsForGPUs renders card-placement flags using probed GPU capabilities and topology.
func mindCardArgsForGPUs(shape fit.CardsShape, h *Help, splitMode string, gpus []probe.GPU, moe bool) []string {
	return mindCardArgsWithPolicy(shape, h, splitMode, PreferLayerSplitFor(gpus, moe))
}

func mindCardArgsWithPolicy(shape fit.CardsShape, h *Help, splitMode string, preferLayer bool) []string {
	layerArgs := func() []string {
		return fit.CardsArgs(shape)[len(fit.Args(shape.Shape)):]
	}
	if len(shape.Cards) <= 1 || shape.MoeCacheMiB > 0 {
		return layerArgs()
	}
	switch strings.ToLower(strings.TrimSpace(splitMode)) {
	case "layer":
		return layerArgs()
	case "tensor":
		if helpSupportsTensorSplit(h) {
			return []string{"--split-mode", "tensor", "--main-gpu", "0"}
		}
		return layerArgs()
	default: // "" or "auto"
		if preferLayer {
			return layerArgs()
		}
		if helpSupportsTensorSplit(h) && balancedCardShares(shape.Cards) {
			return []string{"--split-mode", "tensor", "--main-gpu", "0"}
		}
		return layerArgs()
	}
}

// withUBatch updates an existing -ub/--ubatch-size flag in args when ub exceeds the default 512,
// clamping ub to the active -b/--batch-size so llama-server never sees ub > batch.
func withUBatch(args []string, ub int, known map[string]bool) []string {
	if ub <= 512 || !has(known, "-ub", "--ubatch-size") {
		return args
	}
	batch := 0
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "-b" || args[i] == "--batch-size" {
			if n, err := strconv.Atoi(args[i+1]); err == nil && n > 0 {
				batch = n
			}
		}
	}
	if batch > 0 && ub > batch {
		ub = batch
	}
	if ub <= 512 {
		return args
	}
	out := append([]string(nil), args...)
	for i := 0; i+1 < len(out); i++ {
		if out[i] == "-ub" || out[i] == "--ubatch-size" {
			out[i+1] = strconv.Itoa(ub)
			return out
		}
	}
	return out
}

// effectiveSplitMode returns the last --split-mode / -sm value present in args ("" when absent).
func effectiveSplitMode(args []string, h *Help) string {
	mode := ""
	for _, g := range group(args) {
		if len(g) >= 2 && sameFlagName(g[0], "--split-mode", h) {
			mode = strings.ToLower(strings.TrimSpace(g[1]))
		}
	}
	return mode
}

// effectiveNCpuMoe returns the active --n-cpu-moe / -ncmoe count from args (0 when absent).
func effectiveNCpuMoe(args []string, h *Help) int {
	n := 0
	for _, g := range group(args) {
		if len(g) >= 2 && sameFlagName(g[0], "--n-cpu-moe", h) {
			if v, err := strconv.Atoi(strings.TrimSpace(g[1])); err == nil && v > 0 {
				n = v
			}
		}
	}
	return n
}

// RecommendedThreads returns topology-aware decode (-t) and batch (-tb) CPU thread counts
// for hw and shape (0 means unknown / leave llama-server's default).
//
// Full-GPU runs spend almost no time on CPU and cap threads at min(physical, 8) (and within one
// L3 cache domain when multi-CCD) so background inference never competes with games or desktop
// apps. Partial CPU offload and CPU-only runs bind decode threads to one symmetric L3 CCD on
// multi-CCD CPUs (avoiding cross-CCD Infinity Fabric stalls) and cap Intel hybrid P+E CPUs to
// avoid E-core barrier stragglers; non-hybrid batch prefill (-tb) can still span physical cores.
func RecommendedThreads(hw probe.Hardware, shape fit.Shape) (decode, batch int) {
	phys := hw.PhysicalCores
	if phys <= 0 {
		if hw.Cores >= 2 {
			phys = max(1, hw.Cores/2)
		} else {
			phys = hw.Cores
		}
	}
	if phys <= 0 {
		return 0, 0
	}
	fullGPU := !shape.CPUOnly && shape.NCpuMoe == 0 && shape.CPULayers == 0
	if fullGPU {
		t := min(phys, 8)
		if hw.L3Cores >= 2 && hw.L3Cores < t {
			t = hw.L3Cores
		}
		t = max(1, t)
		return t, t
	}
	if hw.HybridCPU {
		// Cap to avoid spilling ggml thread barriers onto slower E-cores.
		t := max(1, min(phys, 8))
		return t, t
	}
	if hw.L3Cores >= 2 && hw.L3Cores < phys {
		// Decode is cache/latency-bound (one L3 CCD); prompt batch is compute-bound (all physical cores).
		return hw.L3Cores, phys
	}
	return phys, phys
}

// AntiLagArgs returns anti-lag CPU scheduling flags (--poll 0 --prio 0) and topology-bounded
// thread counts (-t / -tb) whenever known confirms the llama-server build supports them.
// llama-server defaults to --poll 50 (busy-spin waiting between tokens), which steals CPU frame
// time from games and co-resident workloads on the same host.
func AntiLagArgs(known map[string]bool, hw probe.Hardware, shape fit.Shape) []string {
	if known == nil {
		return nil
	}
	var out []string
	if known["--poll"] {
		out = append(out, "--poll", "0")
	}
	if known["--prio"] {
		out = append(out, "--prio", "0")
	}
	t, tb := RecommendedThreads(hw, shape)
	if t > 0 && has(known, "-t", "--threads") {
		out = append(out, "-t", strconv.Itoa(t))
	}
	if tb > 0 && has(known, "-tb", "--threads-batch") {
		out = append(out, "-tb", strconv.Itoa(tb))
	}
	return out
}

// moeCacheArgs returns --moe-cache-mib flags for partial-offload MoE runs (nCpuMoe > 0) when the
// server supports it and splitMode is not "tensor" (upstream llama.cpp forbids combining them).
// wantMiB < 0 disables caching, > 0 requests an explicit size, and 0 auto-budgets 60% of free
// headroom above a 768 MiB cuBLAS/CUDA-graph/layered-prefill reserve (rounded to 64 MiB steps,
// minimum 128 MiB; requires >= 1024 MiB total free headroom).
func moeCacheArgs(wantMiB, nCpuMoe int, splitMode string, headroomMiB int, known map[string]bool) []string {
	if known == nil || !known["--moe-cache-mib"] {
		return nil
	}
	if nCpuMoe <= 0 || wantMiB < 0 || strings.EqualFold(strings.TrimSpace(splitMode), "tensor") {
		return nil
	}
	budget := wantMiB
	if budget == 0 {
		avail := headroomMiB - 768
		if avail < 256 {
			return nil
		}
		budget = (avail * 60 / 100) / 64 * 64
		if budget < 128 {
			return nil
		}
	}
	return []string{"--moe-cache-mib", strconv.Itoa(budget)}
}

// withMoECacheCPUShare sets or replaces --moe-cache-cpu-share in args when the server build
// advertises the flag.
func withMoECacheCPUShare(args []string, share float64, h *Help) []string {
	if h != nil && !h.Has("--moe-cache-cpu-share") {
		return args
	}
	if share < 0 {
		share = 0
	}
	if share > 1 {
		share = 1
	}
	val := strconv.FormatFloat(share, 'f', 2, 64)
	return mergeMindArgs(args, []string{"--moe-cache-cpu-share", val}, h)
}

// sameFlagName reports whether a and b refer to the same llama-server flag (including short/long
// aliases and positive/negative boolean pairs like --layered-prefill / --no-layered-prefill).
func sameFlagName(a, b string, h *Help) bool {
	na, nb := normFlag(a), normFlag(b)
	if na == nb {
		return true
	}
	canonical := func(n string) string {
		switch n {
		case "-b", "--batch-size":
			return "--batch-size"
		case "-ub", "--ubatch-size":
			return "--ubatch-size"
		case "-sm", "--split-mode":
			return "--split-mode"
		case "-ts", "--tensor-split":
			return "--tensor-split"
		case "-ncmoe", "--n-cpu-moe":
			return "--n-cpu-moe"
		case "--moe-cache-mib":
			return "--moe-cache-mib"
		case "--moe-cache-cpu-share":
			return "--moe-cache-cpu-share"
		case "--layered-prefill", "--no-layered-prefill", "-lp":
			return "--layered-prefill"
		case "-fa", "--flash-attn":
			return "--flash-attn"
		case "-t", "--threads":
			return "--threads"
		case "-tb", "--threads-batch":
			return "--threads-batch"
		case "--poll":
			return "--poll"
		case "--prio":
			return "--prio"
		case "--prio-batch":
			return "--prio-batch"
		case "-ot", "--override-tensor":
			return "--override-tensor"
		case "-ctk", "--cache-type-k":
			return "--cache-type-k"
		case "-ctv", "--cache-type-v":
			return "--cache-type-v"
		case "--spec-type":
			return "--spec-type"
		case "-md", "--model-draft", "--spec-draft-model":
			return "--spec-draft-model"
		case "--spec-draft-n-max", "--draft", "--draft-n", "--draft-max":
			return "--spec-draft-n-max"
		case "--spec-draft-n-min", "--draft-min", "--draft-n-min":
			return "--spec-draft-n-min"
		case "--spec-draft-n-ubatch":
			return "--spec-draft-n-ubatch"
		case "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl":
			return "--spec-draft-ngl"
		case "-ctkd", "--cache-type-k-draft", "--spec-draft-type-k":
			return "--spec-draft-type-k"
		case "-ctvd", "--cache-type-v-draft", "--spec-draft-type-v":
			return "--spec-draft-type-v"
		}
		return n
	}
	if canonical(na) == canonical(nb) {
		return true
	}
	if h != nil {
		for _, x := range h.Groups[a] {
			if normFlag(x) == nb {
				return true
			}
		}
	}
	return false
}

// mergeMindArgs appends a mind's explicit extra args after engine defaults, stripping any
// conflicting engine default so explicit overrides win without duplicate-flag warnings.
func mergeMindArgs(base, extra []string, h *Help) []string {
	if len(extra) == 0 {
		return base
	}
	eg := group(extra)
	dropTensorSplit := false
	dropMoECache := false
	hasExplicitMoECache := false
	explicitZeroMoECache := false
	for _, o := range eg {
		if sameFlagName(o[0], "--split-mode", h) && len(o) >= 2 {
			if o[1] == "tensor" || o[1] == "none" {
				dropTensorSplit = true
			}
			if o[1] == "tensor" {
				dropMoECache = true
			}
		}
		if sameFlagName(o[0], "--moe-cache-mib", h) {
			hasExplicitMoECache = true
			if len(o) >= 2 && o[1] == "0" {
				explicitZeroMoECache = true
			}
		}
		if sameFlagName(o[0], "--n-cpu-moe", h) {
			dropMoECache = true
		}
	}
	if hasExplicitMoECache && !explicitZeroMoECache && !dropTensorSplit {
		dropMoECache = false
	}
	if explicitZeroMoECache {
		dropMoECache = true
	}
	var out []string
	for _, g := range group(base) {
		drop := false
		if dropTensorSplit && sameFlagName(g[0], "--tensor-split", h) {
			drop = true
		}
		if dropMoECache && (sameFlagName(g[0], "--moe-cache-mib", h) || sameFlagName(g[0], "--moe-cache-cpu-share", h)) {
			drop = true
		}
		for _, o := range eg {
			if sameFlagName(g[0], o[0], h) {
				drop = true
				break
			}
		}
		if !drop {
			out = append(out, g...)
		}
	}
	return append(out, extra...)
}

var (
	reBuf   = regexp.MustCompile(`failed to allocate\s+(?:\S+\s+)?buffer of size\s+(\d+)`)
	reAlloc = regexp.MustCompile(`allocating\s+([\d.]+)\s+MiB on device \d+`)
	reOOM   = regexp.MustCompile(`(?i)out of memory|cudaMalloc failed|failed to allocate|unable to allocate|ErrorOutOfDeviceMemory`)
)

// ParseOOM looks for a memory failure in llama-server's output. failedMiB is the
// size of the last buffer it could not allocate, 0 when none was printed.
func ParseOOM(text string) (oom bool, failedMiB int) {
	if strings.Contains(text, "pinned memory") { // a pinned host buffer that fell back to pageable is not a failure
		var keep []string
		for _, l := range strings.Split(text, "\n") {
			if !strings.Contains(l, "pinned memory") {
				keep = append(keep, l)
			}
		}
		text = strings.Join(keep, "\n")
	}
	if !reOOM.MatchString(text) {
		return false, 0
	}
	if m := reBuf.FindAllStringSubmatch(text, -1); len(m) > 0 {
		b, _ := strconv.ParseFloat(m[len(m)-1][1], 64)
		return true, int(math.Ceil(b / (1 << 20)))
	}
	if m := reAlloc.FindAllStringSubmatch(text, -1); len(m) > 0 {
		f, _ := strconv.ParseFloat(m[len(m)-1][1], 64)
		return true, int(math.Ceil(f))
	}
	return true, 0
}
