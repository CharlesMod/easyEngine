package run

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/core/gguf"
	"github.com/CharlesMod/easyEngine/plan"
)

// draftHeaderMeta captures speculative-decoding metadata read directly from a drafter GGUF header
// (such as DFlash / DFlash2 block_size, target_layers taps, conv/selector modules, and Eagle3/DSpark
// indicators).
type draftHeaderMeta struct {
	Arch             string
	BlockSize        int
	TargetLayers     int
	EmbeddingLen     int
	HasConv          bool
	HasSelector      bool
	DetectedSpecType string
	FileSize         int64
}

// readDraftHeader opens a drafter GGUF file once and returns its parsed Info plus speculative
// metadata keys (dflash.block_size, dflash.target_layers, dflash.conv_kernel_size, etc.).
func readDraftHeader(path string) (gguf.Info, draftHeaderMeta, error) {
	f, err := os.Open(path)
	if err != nil {
		return gguf.Info{}, draftHeaderMeta{}, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return gguf.Info{}, draftHeaderMeta{}, err
	}
	gf, err := gguf.Parse(f, st.Size())
	if err != nil {
		return gguf.Info{}, draftHeaderMeta{FileSize: st.Size()}, err
	}
	info, ierr := gf.Info()
	meta := draftHeaderMeta{
		Arch:     strings.ToLower(strings.TrimSpace(gf.Meta["general.architecture"].Str)),
		FileSize: st.Size(),
	}
	if meta.Arch != "" {
		k := func(s string) string { return meta.Arch + "." + s }
		if v, ok := gf.Meta[k("block_size")].Int(); ok && v > 0 {
			meta.BlockSize = int(v)
		}
		if v, ok := gf.Meta[k("embedding_length")].Int(); ok && v > 0 {
			meta.EmbeddingLen = int(v)
		}
		if v, ok := gf.Meta[k("target_layers")]; ok && v.Kind == gguf.KindInts {
			meta.TargetLayers = len(v.Arr)
		}
		if v, ok := gf.Meta[k("conv_kernel_size")].Int(); ok && v > 0 {
			meta.HasConv = true
		}
		if v, ok := gf.Meta[k("selector_rank")].Int(); ok && v > 0 {
			meta.HasSelector = true
		}
	}
	meta.DetectedSpecType = inferDraftSpecType(path, meta)
	return info, meta, ierr
}

// inferDraftSpecType infers the llama-server --spec-type for an external drafter GGUF from its
// header metadata and filename (falling back to "draft-simple" when a plain causal GGUF is given).
func inferDraftSpecType(path string, meta draftHeaderMeta) string {
	base := strings.ToLower(filepath.Base(path))
	switch {
	case meta.Arch == "dflash":
		if meta.HasConv || meta.HasSelector || strings.Contains(base, "dflash2") || strings.Contains(base, "dflash-2") {
			return "draft-dflash2"
		}
		return "draft-dflash"
	case strings.Contains(meta.Arch, "dspark") || strings.Contains(base, "dspark"):
		return "draft-dspark"
	case strings.Contains(meta.Arch, "eagle") || strings.Contains(base, "eagle3") || strings.Contains(base, "eagle-3"):
		return "draft-eagle3"
	case strings.Contains(base, "dflash2") || strings.Contains(base, "dflash-2"):
		return "draft-dflash2"
	case strings.Contains(base, "dflash"):
		return "draft-dflash"
	case strings.Contains(base, "mtp"):
		return "draft-mtp"
	case meta.Arch != "":
		return "draft-simple"
	default:
		return ""
	}
}

// parseDraftNGL parses -ngld / --spec-draft-ngl values:
// "all" / "auto" / "" -> -1 (all layers on GPU), "none" / "0" -> 0 (CPU only), positive int -> N.
func parseDraftNGL(raw string) int {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "", "all", "auto":
		return -1
	case "none":
		return 0
	}
	if n, err := strconv.Atoi(s); err == nil {
		if n <= 0 {
			return 0
		}
		return n
	}
	return -1
}

// draftSeed models the VRAM, host RAM, KV cache, and verification/block-diffusion compute buffers
// added by an external drafter (draft-dflash2, draft-dflash, draft-dspark, draft-eagle3,
// draft-simple, or external draft-mtp) alongside mtpSeed. It reads the drafter GGUF header when
// present on disk and respects --spec-draft-n-max, -ctkd, -ctvd, -ngld, and --spec-draft-n-ubatch.
func (s *Supervisor) draftSeed(fp fit.Footprint, targetPath string, a FitAsk) fit.Footprint {
	if len(a.draftTypes) == 0 {
		return fp
	}
	// Resolve drafter file path (explicit draftPath, or paired catalog drafter if installed).
	draftPath := a.draftPath
	var catDrafter *catalog.Drafter
	if s != nil {
		if cat, err := s.catalog(); err == nil {
			var cm catalog.Model
			var ok bool
			if a.Model != "" {
				cm, ok = cat.Model(a.Model)
			}
			if !ok && targetPath != "" {
				cm, ok = cat.ModelByName(filepath.Base(targetPath))
			}
			if ok && cm.Drafter != nil {
				catDrafter = cm.Drafter
				if draftPath == "" && s.dir != "" {
					cand := filepath.Join(s.dir, "models", cm.Drafter.File)
					if _, err := os.Stat(cand); err == nil {
						draftPath = cand
					}
				}
			}
		}
	}
	// Nothing to model when only built-in draft-mtp is requested without an external drafter file.
	if draftPath == "" && catDrafter == nil {
		return fp
	}

	isBlockDiff := false
	isEagle := false
	for _, t := range a.draftTypes {
		if catalog.IsBlockDiffusionDraft(t) {
			isBlockDiff = true
		}
		if strings.EqualFold(t, "draft-eagle3") {
			isEagle = true
		}
	}

	var dInfo gguf.Info
	var dMeta draftHeaderMeta
	var haveHeader bool
	if draftPath != "" {
		if info, meta, err := readDraftHeader(draftPath); err == nil {
			dInfo, dMeta, haveHeader = info, meta, true
			if meta.Arch == "dflash" {
				isBlockDiff = true
			}
		} else if meta.FileSize > 0 {
			dMeta = meta
		}
	}

	// 1. Drafter weights split between GPU and host RAM according to -ngld.
	gpuFrac := 1.0
	switch {
	case a.draftNGL == 0:
		gpuFrac = 0
	case a.draftNGL > 0 && haveHeader && dInfo.NLayer > 0 && a.draftNGL < dInfo.NLayer:
		gpuFrac = float64(a.draftNGL) / float64(dInfo.NLayer)
	}

	var totalWeightsMiB float64
	switch {
	case haveHeader && (dInfo.DenseBytes+dInfo.ExpertBytes) > 0:
		totalWeightsMiB = float64(dInfo.DenseBytes+dInfo.ExpertBytes) / (1 << 20)
	case dMeta.FileSize > 0:
		totalWeightsMiB = float64(dMeta.FileSize) / (1 << 20)
	case catDrafter != nil && catDrafter.LoadMiB > 0:
		totalWeightsMiB = float64(catDrafter.LoadMiB)
	case catDrafter != nil && catDrafter.Size > 0:
		totalWeightsMiB = float64(catDrafter.Size) / (1 << 20)
	}
	if totalWeightsMiB > 0 {
		gpuWeights := totalWeightsMiB * gpuFrac
		hostWeights := totalWeightsMiB - gpuWeights
		fp.FixedMiB += gpuWeights
		if fp.WeightsMiB > 0 {
			fp.WeightsMiB += gpuWeights
		}
		fp.HostMiB += hostWeights
	}

	// 2. Drafter KV cache (honoring -ctkd / -ctvd and sliding-window layers, as in real DFlash2 GGUFs).
	draftK, draftV := a.draftK, a.draftV
	if draftK == "" {
		draftK = "f16"
	}
	if draftV == "" {
		draftV = "f16"
	}
	bk, ek := fit.KVBytes(draftK)
	bv, ev := fit.KVBytes(draftV)
	if ek != nil {
		bk = 2
	}
	if ev != nil {
		bv = 2
	}

	if haveHeader && gpuFrac > 0 {
		var fullPerTokMiB, swaPerSlotMiB float64
		if len(dInfo.Layers) > 0 {
			for _, l := range dInfo.Layers {
				if !l.HasKV || l.KVHeads <= 0 {
					continue
				}
				perTok := float64(l.KVHeads) * (float64(l.HeadDimK)*bk + float64(l.HeadDimV)*bv) / (1 << 20)
				if l.SWA && dInfo.SlidingWindow > 0 {
					swaPerSlotMiB += perTok * float64(dInfo.SlidingWindow)
				} else {
					fullPerTokMiB += perTok
				}
			}
		} else if dInfo.NLayer > 0 && dInfo.NKVHead > 0 && dInfo.HeadDimK > 0 {
			perTok := float64(dInfo.NLayer*dInfo.NKVHead) * (float64(dInfo.HeadDimK)*bk + float64(dInfo.HeadDimV)*bv) / (1 << 20)
			if dInfo.SlidingWindow > 0 && dInfo.SWALayers >= dInfo.NLayer {
				swaPerSlotMiB = perTok * float64(dInfo.SlidingWindow)
			} else {
				fullPerTokMiB = perTok
			}
		}
		fp.PerTokenMiB += fullPerTokMiB * gpuFrac
		fp.StatePerSlotMiB += swaPerSlotMiB * gpuFrac
		if dInfo.StateBytesPerSlot > 0 {
			fp.StatePerSlotMiB += (float64(dInfo.StateBytesPerSlot) / (1 << 20)) * gpuFrac
		}
	}

	// 3. Drafter compute, hidden-state tap extraction, and parallel target-verification buffers
	// scaling with --spec-draft-n-max, -ub / --spec-draft-n-ubatch, and target vocab size.
	nMax := a.draftNMax
	if nMax <= 0 {
		switch {
		case dMeta.BlockSize > 0:
			nMax = dMeta.BlockSize
		case catDrafter != nil && catDrafter.DefaultMax > 0:
			nMax = catDrafter.DefaultMax
		case isBlockDiff:
			nMax = 8
		default:
			nMax = 8
		}
	}
	draftUB := a.draftUB
	if draftUB <= 0 {
		draftUB = a.ub
		if draftUB <= 0 {
			draftUB = 512
		}
	}
	var targetVocab int
	if targetPath != "" {
		if tInfo, err := plan.ReadInfo(targetPath); err == nil {
			targetVocab = tInfo.VocabSize
		}
	}
	if targetVocab <= 0 {
		targetVocab = dInfo.VocabSize
	}
	if targetVocab <= 0 {
		targetVocab = 151936 // conservative modern vocab size when target header is unavailable
	}

	// Target-side verification allocates logits for (nMax + 1) drafted positions per step (fp32),
	// even when the drafter weights themselves are offloaded to CPU (-ngld 0).
	verifyLogitsMiB := float64(nMax+1) * float64(targetVocab) * 4.0 / (1 << 20)
	var computeMiB float64
	switch {
	case isBlockDiff:
		taps := dMeta.TargetLayers
		if taps <= 0 {
			taps = 5
		}
		emb := dMeta.EmbeddingLen
		if emb <= 0 {
			emb = 2048
		}
		// Hidden-state tap projection buffer: taps * emb * draftUB * fp32.
		tapBufMiB := float64(taps*emb*draftUB) * 4.0 / (1 << 20)
		// Block-diffusion draft graph scratch (denoising attention + selector + FFN activations)
		// scales with block width nMax when drafter executes on GPU.
		draftScratchMiB := 0.0
		if gpuFrac > 0 {
			draftScratchMiB = math.Max(48.0, float64(nMax)*4.0) * gpuFrac
		}
		computeMiB = tapBufMiB + verifyLogitsMiB + draftScratchMiB
	case isEagle:
		taps := dMeta.TargetLayers
		if taps <= 0 {
			taps = 3
		}
		emb := dMeta.EmbeddingLen
		if emb <= 0 {
			emb = 2048
		}
		tapBufMiB := float64(taps*emb*draftUB) * 4.0 / (1 << 20)
		draftScratchMiB := 0.0
		if gpuFrac > 0 {
			draftScratchMiB = math.Max(32.0, float64(nMax)*3.0) * gpuFrac
		}
		computeMiB = tapBufMiB + verifyLogitsMiB + draftScratchMiB
	default:
		draftScratchMiB := 0.0
		if gpuFrac > 0 {
			draftScratchMiB = math.Max(24.0, float64(nMax)*2.0) * gpuFrac
		}
		computeMiB = verifyLogitsMiB + draftScratchMiB
	}
	fp.FixedMiB += math.Round(computeMiB*10) / 10
	return fp
}

// resolveMindSpec validates a mind's requested --spec-type list and drafter model file against
// the local disk, catalog drafter pairing, and llama-server --help, returning the final spec
// types, resolved drafter path, recommended --spec-draft-n-max (0 if none), and human notes.
func (s *Supervisor) resolveMindSpec(a MindAsk, modelPath string, help *Help, catModel *catalog.Model) (spec []string, draftPath string, defaultNMax int, notes []string) {
	draftPath = strings.TrimSpace(a.Draft)
	if draftPath == "" {
		// Also honor --spec-draft-model / -md / --model-draft passed directly in a.Args.
		for i := 0; i+1 < len(a.Args); i++ {
			if sameFlagName(a.Args[i], "--spec-draft-model", help) {
				draftPath = strings.TrimSpace(a.Args[i+1])
			}
		}
	}
	pairedFile := ""
	pairedCatalog := false
	if draftPath == "" && catModel != nil && catModel.Drafter != nil {
		pairedFile = catModel.Drafter.File
		pairedCatalog = true
		if s != nil && s.dir != "" {
			cand := filepath.Join(s.dir, "models", pairedFile)
			if _, err := os.Stat(cand); err == nil {
				draftPath = cand
				if catModel.Drafter.DefaultMax > 0 {
					defaultNMax = catModel.Drafter.DefaultMax
				}
			}
		}
	}

	draftExists := false
	var draftStatErr error
	if draftPath != "" {
		if _, err := os.Stat(draftPath); err == nil {
			draftExists = true
			if defaultNMax == 0 {
				if _, meta, herr := readDraftHeader(draftPath); herr == nil && meta.BlockSize > 0 {
					defaultNMax = meta.BlockSize
				}
			}
		} else {
			draftStatErr = err
		}
	}

	for _, raw := range a.Spec {
		t := strings.TrimSpace(raw)
		if t == "" {
			continue
		}
		if !helpSupportsSpecType(help, t) {
			notes = append(notes, fmt.Sprintf("%s left out: this llama-server build does not advertise --spec-type %s", t, t))
			continue
		}
		if t == "draft-mtp" {
			if draftPath == "" {
				if !hasMTP(modelPath) {
					notes = append(notes, "draft-mtp left out: the file has no MTP head (no nextn_predict_layers) and no drafter file is named (draft)")
					continue
				}
				spec = append(spec, t)
				continue
			}
			if !helpSupportsDraftModel(help) {
				notes = append(notes, "draft-mtp left out: this llama-server build does not support --spec-draft-model")
				continue
			}
			if !draftExists {
				notes = append(notes, fmt.Sprintf("draft-mtp left out: drafter file %s is missing (%v)", draftPath, draftStatErr))
				continue
			}
			spec = append(spec, t)
			continue
		}
		if catalog.NeedsExternalDraft(t) {
			if !helpSupportsDraftModel(help) {
				notes = append(notes, fmt.Sprintf("%s left out: this llama-server build does not support --spec-draft-model", t))
				continue
			}
			if draftPath == "" {
				if pairedCatalog && pairedFile != "" {
					notes = append(notes, fmt.Sprintf("%s left out: paired drafter file %s is missing from models/", t, pairedFile))
				} else {
					notes = append(notes, fmt.Sprintf("%s left out: no drafter model file is configured (set draft or install paired catalog drafter)", t))
				}
				continue
			}
			if !draftExists {
				notes = append(notes, fmt.Sprintf("%s left out: drafter file %s is missing (%v)", t, draftPath, draftStatErr))
				continue
			}
			spec = append(spec, t)
			continue
		}
		spec = append(spec, t)
	}

	hasDraftSpec := false
	for _, t := range spec {
		if strings.HasPrefix(t, "draft-") {
			hasDraftSpec = true
			break
		}
	}
	if !hasDraftSpec {
		if a.Draft != "" && draftExists {
			notes = append(notes, "the drafter file is not loaded: no draft-* speculation is on")
		}
		draftPath = ""
		defaultNMax = 0
	}
	return spec, draftPath, defaultNMax, notes
}
