package run

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/lifecycle"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/settings"
)

// RunnerKind identifies which inference runtime serves a model.
type RunnerKind string

const (
	RunnerLlama   RunnerKind = "llama"
	RunnerBasalt  RunnerKind = "basalt"
	RunnerTempest RunnerKind = "tempest"
)

// BackendGateInput holds every capability, file, and feature signal checked by SelectBackend.
type BackendGateInput struct {
	Preference    string            // "" | "auto" | "llama" | "basalt" | "tempest"
	BinOverride   string            // optional per-mind binary override
	BackendsCfg   settings.Backends // from settings.json
	DataDir       string
	GPUs          []probe.GPU
	ModelPath     string
	Args          []string
	Spec          []string
	Projector     string
	RequireSlotKV bool // true when llama-server native --slot-save-path parking is required
}

// BackendChoice is the outcome of SelectBackend: the selected runtime, resolved executable path
// (for basalt/tempest), and an explicit human-readable reason for selection or fallback.
type BackendChoice struct {
	Kind   RunnerKind
	Bin    string
	Reason string
}

// IsBasaltPack reports whether path names a .basalt model pack (file or directory).
func IsBasaltPack(path string) bool {
	return strings.HasSuffix(strings.ToLower(strings.TrimSpace(path)), ".basalt")
}

// basaltPackSize returns the total byte size of a .basalt pack (single file or directory).
func basaltPackSize(path string) (int64, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	if !fi.IsDir() {
		return fi.Size(), nil
	}
	var total int64
	err = filepath.WalkDir(path, func(_ string, d os.DirEntry, werr error) error {
		if werr != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if info, err := d.Info(); err == nil {
			total += info.Size()
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	if total <= 0 {
		return 0, fmt.Errorf("basalt pack %q is empty", path)
	}
	return total, nil
}

// SelectBackend chooses between llama-server (universal default), basalt (NVIDIA Blackwell sm_120+),
// and tempest (AMD RDNA 2-4) with explicit capability and compatibility gating.
//
// An alternate backend is selected ONLY when:
//  1. Preference allows it ("auto", "basalt", or "tempest");
//  2. The model is a .basalt pack;
//  3. No llama-server-only feature is required (--lora adapters, native slot-save parking,
//     external --mmproj projector, or llama-server --spec-type);
//  4. Every active GPU matches the backend architecture (Blackwell sm_120+ for basalt;
//     AMD RDNA 2-4 gfx103x/gfx110x/gfx115x/gfx120x for tempest);
//  5. The backend binary is configured or installed.
//
// Otherwise SelectBackend cleanly falls back to RunnerLlama with an explicit Reason.
func SelectBackend(in BackendGateInput) BackendChoice {
	pref := strings.ToLower(strings.TrimSpace(in.Preference))
	if pref == "" {
		pref = strings.ToLower(strings.TrimSpace(in.BackendsCfg.Preference))
	}
	if pref == "" {
		pref = "auto"
	}
	if pref == "llama" {
		return BackendChoice{Kind: RunnerLlama, Reason: "llama-server selected by backend preference"}
	}

	// Determine whether caller explicitly asked for an alternate backend vs auto mode.
	explicitAlt := pref == string(RunnerBasalt) || pref == string(RunnerTempest)

	// Gate 1: Model format (.basalt pack required for basalt/tempest).
	if !IsBasaltPack(in.ModelPath) {
		if explicitAlt {
			return BackendChoice{
				Kind:   RunnerLlama,
				Reason: fmt.Sprintf("%s skipped (falling back to llama-server): model %q is not a .basalt pack", pref, filepath.Base(in.ModelPath)),
			}
		}
		return BackendChoice{Kind: RunnerLlama, Reason: "llama-server default for GGUF model"}
	}

	// Gate 2: Feature compatibility — reject llama-server-only features cleanly.
	if hasLoRAFlag(in.Args) {
		return BackendChoice{
			Kind:   RunnerLlama,
			Reason: fmt.Sprintf("%s skipped (falling back to llama-server): --lora adapters require llama-server", prefLabel(pref)),
		}
	}
	if in.RequireSlotKV {
		return BackendChoice{
			Kind:   RunnerLlama,
			Reason: fmt.Sprintf("%s skipped (falling back to llama-server): llama-server native slot-save parking is required", prefLabel(pref)),
		}
	}
	if strings.TrimSpace(in.Projector) != "" {
		return BackendChoice{
			Kind:   RunnerLlama,
			Reason: fmt.Sprintf("%s skipped (falling back to llama-server): external --mmproj projector requires llama-server", prefLabel(pref)),
		}
	}
	if len(in.Spec) > 0 {
		return BackendChoice{
			Kind:   RunnerLlama,
			Reason: fmt.Sprintf("%s skipped (falling back to llama-server): llama-server --spec-type (%s) requires llama-server", prefLabel(pref), strings.Join(in.Spec, ",")),
		}
	}

	// Gate 3: GPU architecture matching.
	allBlackwell := len(in.GPUs) > 0
	allAMDRDNA := len(in.GPUs) > 0
	for _, g := range in.GPUs {
		if !probe.IsBlackwellSM120(g) {
			allBlackwell = false
		}
		if !probe.IsAMDRDNA2To4(g) {
			allAMDRDNA = false
		}
	}

	wantKind := RunnerKind("")
	switch pref {
	case string(RunnerBasalt):
		if !allBlackwell {
			return BackendChoice{
				Kind:   RunnerLlama,
				Reason: fmt.Sprintf("basalt skipped (falling back to llama-server): GPU %s is not NVIDIA Blackwell sm_120+", gpuArchSummary(in.GPUs)),
			}
		}
		wantKind = RunnerBasalt
	case string(RunnerTempest):
		if !allAMDRDNA {
			return BackendChoice{
				Kind:   RunnerLlama,
				Reason: fmt.Sprintf("tempest skipped (falling back to llama-server): GPU %s is not AMD RDNA 2-4 (gfx103x/gfx110x/gfx115x/gfx120x)", gpuArchSummary(in.GPUs)),
			}
		}
		wantKind = RunnerTempest
	default: // "auto"
		switch {
		case allBlackwell:
			wantKind = RunnerBasalt
		case allAMDRDNA:
			wantKind = RunnerTempest
		default:
			return BackendChoice{
				Kind:   RunnerLlama,
				Reason: fmt.Sprintf("alternate backend skipped (falling back to llama-server): GPU %s is neither NVIDIA Blackwell sm_120+ nor AMD RDNA 2-4", gpuArchSummary(in.GPUs)),
			}
		}
	}

	// Gate 4: Binary installed / configured.
	bin := resolveAltBin(wantKind, in.BinOverride, in.BackendsCfg, in.DataDir)
	if bin == "" {
		return BackendChoice{
			Kind:   RunnerLlama,
			Reason: fmt.Sprintf("%s skipped (falling back to llama-server): %s binary not configured or installed", wantKind, wantKind),
		}
	}

	return BackendChoice{
		Kind:   wantKind,
		Bin:    bin,
		Reason: fmt.Sprintf("selected %s backend for %s serving .basalt pack", wantKind, gpuArchSummary(in.GPUs)),
	}
}

func prefLabel(pref string) string {
	if pref == "basalt" || pref == "tempest" {
		return pref
	}
	return "alternate backend"
}

func hasLoRAFlag(args []string) bool {
	for _, a := range args {
		n := normFlag(a)
		if k := strings.Index(n, "="); k >= 0 {
			n = n[:k]
		}
		if n == "--lora" || n == "--lora-scaled" {
			return true
		}
	}
	return false
}

func gpuArchSummary(gpus []probe.GPU) string {
	if len(gpus) == 0 {
		return "(no GPU)"
	}
	parts := make([]string, 0, len(gpus))
	for _, g := range gpus {
		tag := g.Name
		if tag == "" {
			tag = g.Vendor
		}
		if g.ComputeCap != "" {
			tag += " cc=" + g.ComputeCap
		} else if a := probe.AMDGFXArch(g); a != "" {
			tag += " " + a
		}
		parts = append(parts, tag)
	}
	return strings.Join(parts, ", ")
}

func resolveAltBin(kind RunnerKind, override string, cfg settings.Backends, dataDir string) string {
	var cands []string
	if o := strings.TrimSpace(override); o != "" {
		cands = append(cands, o)
	}
	switch kind {
	case RunnerBasalt:
		if p := strings.TrimSpace(cfg.BasaltBin); p != "" {
			cands = append(cands, p)
		}
	case RunnerTempest:
		if p := strings.TrimSpace(cfg.TempestBin); p != "" {
			cands = append(cands, p)
		}
	}
	name := string(kind)
	if dataDir != "" {
		cands = append(cands,
			filepath.Join(dataDir, "backends", name, "bin", name),
			filepath.Join(dataDir, "backends", name, name),
		)
	}
	for _, p := range cands {
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
			return p
		}
	}
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	return ""
}

// AltHelp holds parsed --help and `serve --help` flag discovery for a basalt or tempest binary.
type AltHelp struct {
	Help               *Help
	Raw                string
	HasServeSubcommand bool
}

func (h *AltHelp) Has(names ...string) bool {
	if h == nil || h.Help == nil {
		return false
	}
	return h.Help.Has(names...)
}

// KVDiskSupportsAuto reports whether the binary's --kv-disk help mentions "auto" as an accepted value.
func (h *AltHelp) KVDiskSupportsAuto() bool {
	if h == nil {
		return false
	}
	if h.Help != nil {
		if strings.Contains(strings.ToLower(h.Help.Placeholder["--kv-disk"]), "auto") {
			return true
		}
	}
	for _, line := range strings.Split(h.Raw, "\n") {
		l := strings.ToLower(strings.TrimSpace(line))
		if strings.HasPrefix(l, "--kv-disk") && strings.Contains(l, "auto") {
			return true
		}
	}
	return false
}

// KVDiskRequiresNumericResident reports whether the binary's --kv-disk help explicitly requires
// a numeric --kv-resident N (as in real basalt v0.12.0).
func (h *AltHelp) KVDiskRequiresNumericResident() bool {
	if h == nil {
		return false
	}
	raw := strings.ToLower(h.Raw)
	idx := strings.Index(raw, "--kv-disk")
	if idx < 0 {
		return false
	}
	end := min(len(raw), idx+360)
	snippet := raw[idx:end]
	return strings.Contains(snippet, "explicit") && strings.Contains(snippet, "--kv-resident")
}

// ParseAltHelp parses combined `--help` and `serve --help` text from basalt or tempest.
func ParseAltHelp(mainText, serveText string) *AltHelp {
	combined := strings.TrimSpace(mainText + "\n" + serveText)
	if combined == "" {
		return nil
	}
	// Normalize leading spaces on indented option lines (e.g. "  --kv-resident N|host|auto")
	// so ParseHelp extracts every flag and placeholder cleanly.
	var norm strings.Builder
	for _, line := range strings.Split(combined, "\n") {
		trimmed := strings.TrimLeft(line, " \t")
		if strings.HasPrefix(trimmed, "-") {
			norm.WriteString(trimmed)
		} else {
			norm.WriteString(line)
		}
		norm.WriteByte('\n')
	}
	h := ParseHelp(norm.String())
	hasServe := strings.Contains(strings.ToLower(mainText), " serve ") ||
		strings.Contains(strings.ToLower(serveText), "--port") ||
		strings.Contains(strings.ToLower(serveText), "serve.server")
	return &AltHelp{
		Help:               h,
		Raw:                combined,
		HasServeSubcommand: hasServe,
	}
}

var altHelpCache sync.Map // bin path -> *AltHelp

func altHelpOf(bin, dataDir string, kind RunnerKind, env []string) *AltHelp {
	if v, ok := altHelpCache.Load(bin); ok {
		h, _ := v.(*AltHelp)
		return h
	}
	runEnv := append([]string{}, os.Environ()...)
	runEnv = append(runEnv, env...)
	if kind == RunnerBasalt {
		runEnv = withCUDA13LibPath(runEnv, dataDir)
	}
	runHelp := func(args ...string) string {
		// network timeout: bounded local --help probe
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, args...)
		cmd.Dir = filepath.Dir(bin)
		cmd.Env = runEnv
		out, _ := cmd.CombinedOutput()
		return string(out)
	}
	mainOut := runHelp("--help")
	serveOut := ""
	if strings.Contains(strings.ToLower(mainOut), " serve ") {
		serveOut = runHelp("serve", "--help")
	}
	h := ParseAltHelp(mainOut, serveOut)
	if h != nil {
		altHelpCache.Store(bin, h)
	}
	return h
}

// readBasaltPackArch reads the architecture string from a .basalt v2/v3 model pack's "meta"
// section (e.g. "qwen4exp", "deepseek41", "mistral5", "museglimmer"). Returns "" when path is
// missing, synthetic, or uses an unrecognized layout.
func readBasaltPackArch(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	var hdr [64]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return ""
	}
	if string(hdr[:8]) != "BASALTMF" {
		return ""
	}
	nSec := binary.LittleEndian.Uint32(hdr[12:16])
	if nSec == 0 || nSec > 512 {
		return ""
	}
	var ent [128]byte
	for i := uint32(0); i < nSec; i++ {
		if _, err := io.ReadFull(f, ent[:]); err != nil {
			return ""
		}
		nameEnd := 0
		for nameEnd < 64 && ent[nameEnd] != 0 {
			nameEnd++
		}
		if string(ent[:nameEnd]) != "meta" {
			continue
		}
		off := int64(binary.LittleEndian.Uint64(ent[64:72]))
		sz := int64(binary.LittleEndian.Uint64(ent[72:80]))
		if off < 0 || sz <= 0 || sz > 4<<20 {
			return ""
		}
		buf := make([]byte, sz)
		if _, err := f.ReadAt(buf, off); err != nil {
			return ""
		}
		var meta struct {
			Arch   string         `json:"arch"`
			GGUFKV map[string]any `json:"gguf_kv"`
		}
		if json.Unmarshal(buf, &meta) != nil {
			return ""
		}
		if meta.Arch != "" {
			return strings.ToLower(strings.TrimSpace(meta.Arch))
		}
		if v, ok := meta.GGUFKV["general.architecture"].(string); ok {
			return strings.ToLower(strings.TrimSpace(v))
		}
		return ""
	}
	return ""
}

// helpMentionsKVFormat reports whether the binary's --kv help text advertises token fmtName.
func (h *AltHelp) helpMentionsKVFormat(fmtName string) bool {
	if h == nil || !h.Has("--kv") {
		return false
	}
	return strings.Contains(strings.ToLower(h.Raw), strings.ToLower(fmtName))
}

// basaltKVFormat chooses a safe --kv compression format for basalt (or tempest when explicitly
// requested) based on pack architecture, VRAM tier, and whether --kv-disk is active.
func basaltKVFormat(kind RunnerKind, packArch, shapeKV string, vramMiB int, kvDiskActive bool, h *AltHelp) string {
	if h == nil || !h.Has("--kv") {
		return ""
	}
	// If the caller explicitly chose a basalt/tempest KV format in shape.KVType, honor it
	// (unless --kv-disk requires int8/fp16).
	switch strings.ToLower(strings.TrimSpace(shapeKV)) {
	case "fp16", "int8", "fp8", "nvfp4", "k8v4", "k8v5", "f32":
		v := strings.ToLower(strings.TrimSpace(shapeKV))
		if kvDiskActive && v != "int8" && v != "fp16" {
			if h.helpMentionsKVFormat("int8") {
				return "int8"
			}
			return "fp16"
		}
		if h.helpMentionsKVFormat(v) {
			return v
		}
	}
	if kind != RunnerBasalt {
		// Tempest (AMD RDNA) does not use NVIDIA Blackwell NVFP4; only pass --kv int8 when
		// disk-backed KV streaming explicitly requests it.
		if kvDiskActive && h.helpMentionsKVFormat("int8") {
			return "int8"
		}
		return ""
	}
	// Architectures that refuse nvfp4/int8 in basalt v0.12.0 (deepseek41, ernie55, mistral5).
	switch {
	case strings.Contains(packArch, "deepseek"), strings.Contains(packArch, "ernie"), strings.Contains(packArch, "mistral"):
		if h.helpMentionsKVFormat("fp8") {
			return "fp8"
		}
		return ""
	}
	// Disk-backed KV streaming on basalt requires --kv int8 or --kv fp16 (never nvfp4).
	if kvDiskActive {
		if h.helpMentionsKVFormat("int8") {
			return "int8"
		}
		return ""
	}
	// On 8-24 GiB Blackwell cards (e.g. RTX 5070 Ti / 5080 16 GB), NVFP4 KV cache halves
	// KV VRAM vs int8 and delivers 3.6x faster decode & 6.5x faster prefill without OOMing.
	if vramMiB > 0 && vramMiB <= 24576 && h.helpMentionsKVFormat("nvfp4") {
		return "nvfp4"
	}
	if h.helpMentionsKVFormat("int8") {
		return "int8"
	}
	return ""
}

// BuildAltBackendArgs builds exact CLI arguments for basalt or tempest (`basalt serve MODEL.basalt
// --host ... --port ...`), choosing safe KV compression (--kv nvfp4 / int8) by VRAM tier and
// wiring optional native KV tiering flags (--kv-resident, --kv-disk, and
// --conversation-cache-disk-mib / --conversation-cache-dir / --conversation-cache-eviction)
// strictly when configured and supported by --help and the pack.
func BuildAltBackendArgs(
	kind RunnerKind,
	modelPath, host string,
	port int,
	alias string,
	shape fit.Shape,
	gpuCount int,
	vramMiB int,
	kvTier settings.KVTier,
	kvCacheDir string,
	extraArgs []string,
	h *AltHelp,
) (args []string, notes []string) {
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

	if h == nil || h.HasServeSubcommand {
		args = []string{"serve", modelPath}
	} else {
		args = []string{"--model", modelPath}
	}
	args = append(args, "--host", host, "--port", strconv.Itoa(port))

	if alias != "" && (h == nil || h.Has("--alias")) && !hasFlagIn(extraArgs, "--alias") {
		args = append(args, "--alias", alias)
	}
	if shape.CtxPerSlot > 0 && (h == nil || h.Has("--max-context")) && !hasFlagIn(extraArgs, "--max-context") {
		args = append(args, "--max-context", strconv.Itoa(shape.CtxPerSlot))
	}
	if shape.Slots > 1 && (h == nil || h.Has("--max-running")) && !hasFlagIn(extraArgs, "--max-running") {
		args = append(args, "--max-running", strconv.Itoa(shape.Slots))
	}
	if gpuCount > 0 && (h == nil || h.Has("--gpu")) && !hasFlagIn(extraArgs, "--gpu") {
		ids := make([]string, gpuCount)
		for i := 0; i < gpuCount; i++ {
			ids[i] = strconv.Itoa(i)
		}
		args = append(args, "--gpu", strings.Join(ids, ","))
	}
	if h != nil && h.Has("--health-loading") && !hasFlagIn(extraArgs, "--health-loading") {
		args = append(args, "--health-loading", "503")
	}

	// Native KV compression and optional KV tiering flags for basalt / tempest.
	mode := strings.ToLower(strings.TrimSpace(kvTier.Mode))
	if mode == "" {
		mode = "auto"
	}
	packArch := readBasaltPackArch(modelPath)
	resVal := strings.TrimSpace(kvTier.Resident)
	diskVal := strings.TrimSpace(kvTier.Disk)

	// Decide whether --kv-disk will be emitted so --kv chooses a compatible format (int8 vs nvfp4).
	kvDiskFlag := ""
	if mode != "off" && h != nil && diskVal != "" && !strings.EqualFold(diskVal, "off") && h.Has("--kv-disk") && !hasFlagIn(extraArgs, "--kv-disk") {
		if strings.EqualFold(diskVal, "auto") {
			if h.KVDiskSupportsAuto() {
				kvDiskFlag = "auto"
			} else if kvCacheDir != "" {
				if h.KVDiskRequiresNumericResident() && (!isPositiveIntStr(resVal) || shape.Slots > 1) {
					notes = append(notes, fmt.Sprintf("%s: --kv-disk DIR requires numeric kv_tier.resident (e.g. 20480) and single slot on this build; skipped", kind))
				} else {
					kvDiskFlag = filepath.Join(kvCacheDir, "kv-disk")
				}
			}
		} else {
			if h.KVDiskRequiresNumericResident() && (!isPositiveIntStr(resVal) || shape.Slots > 1) {
				notes = append(notes, fmt.Sprintf("%s: --kv-disk %s requires numeric kv_tier.resident (e.g. 20480) and single slot on this build; skipped", kind, diskVal))
			} else {
				kvDiskFlag = diskVal
			}
		}
	}

	// Choose KV storage compression format (--kv nvfp4 / int8 / fp8) when not overridden in extraArgs.
	if h != nil && !hasFlagIn(extraArgs, "--kv") {
		if kvFmt := basaltKVFormat(kind, packArch, shape.KVType, vramMiB, kvDiskFlag != "", h); kvFmt != "" {
			args = append(args, "--kv", kvFmt)
		}
	}

	if mode != "off" && h != nil {
		// Never pass --kv-resident auto unconditionally to basalt: real basalt v0.12.0 rejects
		// `--kv-resident auto` on qwen4exp and mistral5. Only pass --kv-resident when explicitly
		// configured in kv_tier.resident, and skip `auto` with a note on packs known to refuse it.
		if resVal != "" && !strings.EqualFold(resVal, "off") && resVal != "0" && h.Has("--kv-resident") && !hasFlagIn(extraArgs, "--kv-resident") {
			if kind == RunnerBasalt && strings.EqualFold(resVal, "auto") && (strings.Contains(packArch, "qwen4") || strings.Contains(packArch, "mistral5")) {
				notes = append(notes, fmt.Sprintf("%s: --kv-resident auto is not supported by %s; skipped (set numeric cell count or leave unset)", kind, packArch))
			} else {
				args = append(args, "--kv-resident", resVal)
			}
		}

		if kvDiskFlag != "" {
			args = append(args, "--kv-disk", kvDiskFlag)
		}

		if kvTier.SlotCacheMaxMiB > 0 && h.Has("--conversation-cache-disk-mib") && !hasFlagIn(extraArgs, "--conversation-cache-disk-mib") {
			args = append(args, "--conversation-cache-disk-mib", strconv.Itoa(kvTier.SlotCacheMaxMiB))
			if kvCacheDir != "" && h.Has("--conversation-cache-dir") && !hasFlagIn(extraArgs, "--conversation-cache-dir") {
				args = append(args, "--conversation-cache-dir", filepath.Join(kvCacheDir, "conversations"))
			}
			if h.Has("--conversation-cache-eviction") && !hasFlagIn(extraArgs, "--conversation-cache-eviction") {
				args = append(args, "--conversation-cache-eviction", "lru")
			}
		}
	}

	if len(extraArgs) > 0 {
		args = append(args, extraArgs...)
	}
	return args, notes
}

func isPositiveIntStr(s string) bool {
	n, err := strconv.Atoi(strings.TrimSpace(s))
	return err == nil && n > 0
}

// findCUDA13LibDirs finds easyEngine backend directories under <dataDir>/backends containing
// CUDA 13 runtime shared libraries (libcublasLt.so.13 on Unix, cublasLt64_13.dll on Windows)
// so basalt can load CUDA 13 cuBLAS even when CUDA 13 is not in system ld.so.conf.
func findCUDA13LibDirs(dataDir string) []string {
	if strings.TrimSpace(dataDir) == "" {
		return nil
	}
	root := filepath.Join(dataDir, "backends")
	if !realDir(root) {
		return nil
	}
	wantFiles := map[string]bool{
		"libcublasLt.so.13": true,
		"libcudart.so.13":   true,
	}
	if runtime.GOOS == "windows" {
		wantFiles = map[string]bool{
			"cublasLt64_13.dll": true,
			"cudart64_13.dll":   true,
		}
	}
	seen := map[string]bool{}
	var dirs []string
	rootDepth := strings.Count(filepath.Clean(root), string(os.PathSeparator))
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			// Skip symlinked directories to avoid traversal loops, but allow
			// regular SONAME file symlinks (e.g. libcublasLt.so.13 -> .13.1.1.3).
			if fi, serr := os.Stat(p); serr != nil || fi.IsDir() {
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}
		}
		depth := strings.Count(filepath.Clean(p), string(os.PathSeparator)) - rootDepth
		if d.IsDir() {
			if depth > 3 {
				return filepath.SkipDir
			}
			return nil
		}
		if wantFiles[d.Name()] {
			dir := filepath.Dir(p)
			if !seen[dir] {
				seen[dir] = true
				dirs = append(dirs, dir)
			}
		}
		return nil
	})
	sort.Slice(dirs, func(i, j int) bool {
		a, b := strings.ToLower(dirs[i]), strings.ToLower(dirs[j])
		a13, b13 := strings.Contains(a, "cuda13"), strings.Contains(b, "cuda13")
		if a13 != b13 {
			return a13
		}
		return a < b
	})
	return dirs
}

func withCUDA13LibPath(env []string, dataDir string) []string {
	dirs := findCUDA13LibDirs(dataDir)
	if len(dirs) == 0 {
		return env
	}
	key := "LD_LIBRARY_PATH"
	if runtime.GOOS == "windows" {
		key = "PATH"
	}
	return prependPathListEnv(env, key, dirs)
}

func prependPathListEnv(env []string, key string, dirs []string) []string {
	if len(dirs) == 0 {
		return env
	}
	prefix := key + "="
	sep := string(os.PathListSeparator)
	var existing string
	for _, e := range env {
		if strings.HasPrefix(e, prefix) {
			existing = strings.TrimPrefix(e, prefix)
		}
	}
	seen := map[string]bool{}
	var merged []string
	for _, d := range dirs {
		if d != "" && !seen[d] {
			seen[d] = true
			merged = append(merged, d)
		}
	}
	for _, d := range strings.Split(existing, sep) {
		if d != "" && !seen[d] {
			seen[d] = true
			merged = append(merged, d)
		}
	}
	return withEnvOverride(env, key, strings.Join(merged, sep))
}

// altBackendEnv builds the child environment for basalt (CUDA + CUDA 13 runtime libs from
// easyEngine backends/) or tempest (ROCm/HIP).
func altBackendEnv(kind RunnerKind, dataDir string, base []string, cudaUUIDs []string, amdIndices []int) []string {
	env := append([]string{}, os.Environ()...)
	env = append(env, base...)
	switch kind {
	case RunnerBasalt:
		env = withCUDA13LibPath(env, dataDir)
		if len(cudaUUIDs) > 0 {
			env = withEnvOverride(env, "CUDA_DEVICE_ORDER", "PCI_BUS_ID")
			env = withEnvOverride(env, "CUDA_VISIBLE_DEVICES", strings.Join(cudaUUIDs, ","))
		}
	case RunnerTempest:
		if len(amdIndices) > 0 {
			ids := make([]string, len(amdIndices))
			for i, idx := range amdIndices {
				ids[i] = strconv.Itoa(idx)
			}
			joined := strings.Join(ids, ",")
			env = withEnvOverride(env, "HIP_VISIBLE_DEVICES", joined)
			env = withEnvOverride(env, "ROCR_VISIBLE_DEVICES", joined)
		}
	}
	return env
}

var altListensRe = regexp.MustCompile(`(?i)\blistening on https?://|server is listening|\[server\]\s+(ready|loaded)\b|\bready\s+https?://`)

func saysAltListening(l string) bool { return altListensRe.MatchString(l) }

// altBackendHealthy checks GET /health for basalt or tempest. In addition to HTTP 200, if the
// JSON payload includes a "loaded" boolean field (as real basalt serve does), loaded must be true
// unless allowUnloaded is set (e.g. --lazy mode).
func altBackendHealthy(client *http.Client, baseURL string, allowUnloaded bool) bool {
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	resp, err := client.Get(baseURL + "/health")
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	if resp.StatusCode != http.StatusOK {
		return false
	}
	if allowUnloaded {
		return true
	}
	var body struct {
		Loaded *bool `json:"loaded"`
	}
	if json.Unmarshal(raw, &body) == nil && body.Loaded != nil && !*body.Loaded {
		return false
	}
	return true
}

func argsContainFlag(args []string, flag string) bool {
	t := normFlag(flag)
	for _, a := range args {
		n := normFlag(a)
		if k := strings.Index(n, "="); k >= 0 {
			n = n[:k]
		}
		if n == t {
			return true
		}
	}
	return false
}

// startAltMind launches a basalt or tempest server for a mind with full event-driven readiness,
// CUDA 13 / ROCm environment pinning, native KV tiering flags, and graceful stop handling.
func (s *Supervisor) startAltMind(
	ctx context.Context,
	a MindAsk,
	ans FitAnswer,
	shape fit.CardsShape,
	choice BackendChoice,
	port int,
	pic gpusense.Picture,
	uuids []string,
	amdIndices []int,
	activeGPUs []probe.GPU,
	samplerID string,
	profiles map[string]catalog.SamplerProfile,
	notes []string,
	t0 time.Time,
	load []Took,
	mark func(string),
) (Mind, error) {
	altHelp := altHelpOf(choice.Bin, s.dir, choice.Kind, s.cfg.ExtraEnv)
	mark("flags")

	kvCacheDir := filepath.Join(s.dir, "kv-tier", "minds", a.Name)
	_ = os.MkdirAll(kvCacheDir, 0o700)
	kvTier := s.KVTierSettings()
	var activeVRAMMiB int
	if len(activeGPUs) > 0 {
		activeVRAMMiB = activeGPUs[0].VRAMTotalMiB
	}
	args, kvNotes := BuildAltBackendArgs(
		choice.Kind,
		ans.Path,
		"127.0.0.1",
		port,
		a.Name,
		shape.Shape,
		len(a.Cards),
		activeVRAMMiB,
		kvTier,
		kvCacheDir,
		a.Args,
		altHelp,
	)
	var tunedKey TuneKey
	var tuned TuneEntry
	var hasTuned bool
	if len(activeGPUs) > 0 {
		topo := probe.AnalyzeTopology(activeGPUs)
		tunedKey = TuneKey{
			TopoFingerprint: topo.Fingerprint,
			BackendTag:      string(choice.Kind),
			ModelKey:        filepath.Base(ans.Path),
		}
		if e, ok := LoadTuneStore(s.dir).Lookup(tunedKey); ok {
			tuned, hasTuned = e, true
			args = applyAltTuneEntry(args, choice.Kind, ans.Path, tuned, a.Args, altHelp)
			notes = append(notes, fmt.Sprintf("applied tuned %s profile %q", choice.Kind, tuned.Winner))
		}
	}
	allowUnloaded := argsContainFlag(args, "--lazy")
	notes = append(notes, choice.Reason)
	notes = append(notes, kvNotes...)

	var activePeakBW float64
	if len(activeGPUs) > 0 {
		activePeakBW = activeGPUs[0].PeakBWGbps
		if activePeakBW <= 0 {
			activePeakBW = probe.PeakBandwidthGBs(activeGPUs[0].Name)
		}
	}

	env := altBackendEnv(choice.Kind, s.dir, s.cfg.ExtraEnv, uuids, amdIndices)
	if hasTuned && len(tuned.Env) > 0 {
		env = applyTuneEnv(env, tuned.Env, s.cfg.ExtraEnv)
	}
	logPath := filepath.Join(s.dir, "logs", "mind-"+a.Name+".log")
	_ = os.MkdirAll(filepath.Dir(logPath), 0o755)
	sink, err := lifecycle.OpenLog(logPath)
	if err != nil {
		return Mind{}, err
	}

	s.minds.mu.Lock()
	note := s.minds.notes[a.Name]
	if s.minds.given == nil {
		s.minds.given = map[string][2]int{}
	}
	if _, ok := s.minds.given[a.Name]; !ok {
		s.minds.given[a.Name] = [2]int{a.Slots, shape.CtxPerSlot}
	}
	s.minds.mu.Unlock()

	mr := &mindRun{
		ask:              a,
		inAir:            map[int]int{},
		activeWeightsMiB: ans.activeWeightsMiB,
		activePeakBWGbps: activePeakBW,
		Mind: Mind{
			Name:           a.Name,
			Model:          ans.Model,
			Path:           ans.Path,
			Cards:          append([]int(nil), a.Cards...),
			Shape:          shape,
			CtxPerSlot:     shape.CtxPerSlot,
			Phase:          "starting",
			Port:           port,
			Started:        time.Now(),
			Log:            logPath,
			Sampler:        samplerID,
			Backend:        string(choice.Kind),
			BackendReason:  choice.Reason,
			Notes:          notes,
			DefaultSampler: a.DefaultSampler,
			profiles:       profiles,
			LastShape:      note,
		},
		ready: make(chan struct{}),
	}

	url := fmt.Sprintf("http://127.0.0.1:%d", port)
	var once sync.Once
	settle := func(phase, why string) {
		once.Do(func() {
			s.minds.mu.Lock()
			mr.Phase, mr.Why = phase, why
			m := mr.Mind
			s.minds.mu.Unlock()
			s.say("minds", m.Name, m)
			close(mr.ready)
		})
	}

	var loadMu sync.Mutex
	loadCopy := append([]Took(nil), load...)
	markLocal := func(step string) {
		mark(step)
		loadMu.Lock()
		loadCopy = append(loadCopy, Took{step, time.Since(t0).Seconds()})
		loadMu.Unlock()
	}

	listening := false
	asking := make(chan struct{}, 1)
	healthClient := &http.Client{Timeout: 5 * time.Second}
	// watchdog for silence: a mind server that prints nothing for LoadTimeout while loading has hung
	quiet := host.NewSilence(s.cfg.LoadTimeout, func() { settle("ended", "the server said nothing while loading") })
	probeHealth := func() {
		select {
		case <-mr.ready:
			return
		default:
		}
		select {
		case asking <- struct{}{}:
			go func() {
				defer func() { <-asking }()
				if altBackendHealthy(healthClient, url, allowUnloaded) {
					quiet.Stop()
					markLocal("up")
					loadMu.Lock()
					took := append(append([]Took(nil), loadCopy...), Took{"total", time.Since(t0).Seconds()})
					loadMu.Unlock()
					s.minds.mu.Lock()
					mr.Load = took
					s.minds.mu.Unlock()
					settle("ready", "")
				}
			}()
		default:
		}
	}

	var rqMu sync.Mutex
	var rq *host.Silence
	armRQ := func() {
		// watchdog for silence: ReadyQuiet after a log line triggers one /health check for alt backends
		rq = host.NewSilence(s.cfg.ReadyQuiet, func() {
			rqMu.Lock()
			rq = nil
			rqMu.Unlock()
			probeHealth()
		})
	}
	stopRQ := func() {
		rqMu.Lock()
		if rq != nil {
			rq.Stop()
			rq = nil
		}
		rqMu.Unlock()
	}

	sink.OnLine(func(l string) {
		quiet.Heard()
		if !listening && saysAltListening(l) {
			listening = true
			markLocal("listening")
		}
		rqMu.Lock()
		if rq == nil {
			armRQ()
		} else {
			rq.Heard()
		}
		rqMu.Unlock()
		if listening {
			probeHealth()
		}
	})

	s.logf("mind %s: %s %s", a.Name, choice.Bin, strings.Join(args, " "))
	proc, err := s.cfg.Group.Launch(lifecycle.Spec{
		Name: string(choice.Kind),
		Path: choice.Bin,
		Args: args,
		Dir:  filepath.Dir(choice.Bin),
		Env:  env,
		Log:  sink,
	})
	markLocal("launch")
	if err != nil {
		stopRQ()
		quiet.Stop()
		sink.Close()
		return Mind{}, err
	}
	s.minds.mu.Lock()
	mr.proc, mr.Pid = proc, proc.Pid
	s.minds.m[a.Name] = mr
	snap := mr.Mind
	s.minds.mu.Unlock()
	s.say("minds", a.Name, snap)

	go func() {
		<-proc.Done()
		stopRQ()
		quiet.Stop()
		sink.Close()
		oom, _ := ParseOOM(proc.Tail())
		s.minds.mu.Lock()
		wasReady := mr.Phase == "ready"
		mr.oom = oom
		s.minds.mu.Unlock()
		if hasTuned && !wasReady {
			_ = LoadTuneStore(s.dir).MarkLoadFailed(tunedKey)
			s.logf("mind %s: tuned %s profile %q failed during startup; latched load_failed in tune.json", mr.Name, choice.Kind, tuned.Winner)
		}
		settle("ended", fmt.Sprintf("the %s server ended while loading: %s", choice.Kind, lastLine(proc.Tail())))
		s.minds.mu.Lock()
		still := s.minds.m[mr.Name] == mr
		if mr.Phase != "ended" {
			mr.Phase, mr.Why = "ended", fmt.Sprintf("the %s server ended", choice.Kind)
		}
		m := mr.Mind
		s.minds.mu.Unlock()
		if still {
			s.say("minds", m.Name, m)
		}
	}()

	select {
	case <-mr.ready:
		stopRQ()
	case <-ctx.Done():
	}

	s.minds.mu.Lock()
	m := mr.Mind
	s.minds.mu.Unlock()
	if m.Phase == "ready" {
		gpu := mindGPUName(pic.Adapters, m.Cards)
		key := ""
		if gpu != "" && m.Path != "" {
			key = s.mindKey(m.Path, gpu)
		}
		perf := s.recordMindWake(key, time.Since(t0).Seconds())
		s.minds.mu.Lock()
		mr.gpu, mr.bookKey = gpu, key
		mr.PrefillTokPerS = perf.PrefillTokPerS
		mr.DecodeTokPerS = perf.DecodeTokPerS
		mr.WakeSeconds = perf.WakeSeconds
		s.minds.mu.Unlock()
	}
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	return mr.Mind, nil
}
