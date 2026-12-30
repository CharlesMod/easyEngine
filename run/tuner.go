package run

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/lifecycle"
	"github.com/CharlesMod/easyEngine/plan"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/settings"
)

const (
	tuneSeedPass1 = 42
	tuneSeedPass2 = 73
	// ~64 tokens so the untimed warmup exercises the full batch-prefill kernel path
	// (avoiding a one-time cold cuBLAS/FA JIT spike on stock Pass 1 Probe 0).
	tuneWarmupPrompt   = "Summarize in one short sentence what a deterministic unit test verifies when checking buffer alignment, memory limits, cache locality, floating-point accumulation order, thread scheduling, and exact token-digest reproducibility across repeated model runs on the same GPU."
	defaultTuneMinGain = 2.0
	defaultTuneTokens  = 128
)

// TuneProbes are the fixed synthetic prompts used by the A/B-B/A calibrator: code, reasoning,
// and structured JSON. They are self-contained and never touch user data.
var TuneProbes = []string{
	"Write a Python implementation of a thread-safe queue with delayed retries, timeouts, and unit tests.",
	"Explain the pros and cons of replacing a central train station with two smaller ones. Give a detailed plan.",
	"Return an array of 120 JSON objects with fields id, region, online, and uptime. Start at id 1.",
}

// buildTuneProbes returns TuneProbes directly when promptTokens <= 0, or deterministically pads
// each synthetic probe with varied structured engineering passages to reach approximately
// promptTokens (~4 chars/token) so long-context prefill+decode knobs (MoE CPU share, KV format,
// layered prefill) are calibrated under realistic prompt depths.
func buildTuneProbes(promptTokens int) []string {
	if promptTokens <= 0 {
		return append([]string(nil), TuneProbes...)
	}
	targetChars := promptTokens * 4
	out := make([]string, len(TuneProbes))
	for i, base := range TuneProbes {
		var b strings.Builder
		b.Grow(targetChars + len(base) + 256)
		b.WriteString("Reference engineering dossier (synthetic calibration context):\n")
		for sec := 1; b.Len() < targetChars; sec++ {
			fmt.Fprintf(&b, "Section %d.%d: Module node-%02d-%04d processes shard=%d batch=%d window=%d checksum=%08x. ",
				i+1, sec, (i+sec)%19, sec*17+i, (sec*7)%64, 512+((sec*13)%4)*512, 2048+(sec%8)*1024, uint32(sec*2654435761+i*97))
			b.WriteString("Ensure bounded queue depth, deterministic retry jitter, cache-line alignment, and zero allocation drift across stages.\n")
		}
		b.WriteString("\nTask:\n")
		b.WriteString(base)
		out[i] = b.String()
	}
	return out
}

// TuneSample holds the deterministic output digest and timing of one synthetic probe call.
type TuneSample struct {
	Task            int     `json:"task"`
	Digest          string  `json:"digest"`
	PromptTokens    int     `json:"prompt_tokens"`
	PredictedTokens int     `json:"predicted_tokens"`
	PrefillMs       float64 `json:"prefill_ms"`
	DecodeMs        float64 `json:"decode_ms"`
}

// TuneCandidate describes one launch configuration evaluated against the "stock" baseline.
type TuneCandidate struct {
	Name             string     `json:"name"`
	Runner           RunnerKind `json:"runner,omitempty"`
	Args             []string   `json:"args,omitempty"`
	Env              []string   `json:"env,omitempty"`
	SplitMode        string     `json:"split_mode,omitempty"`
	UBatch           int        `json:"ubatch,omitempty"`
	Threads          int        `json:"threads,omitempty"`
	MoECacheMiB      int        `json:"moe_cache_mib,omitempty"`
	MoECacheCPUShare *float64   `json:"moe_cache_cpu_share,omitempty"`
	LayeredPrefill   *bool      `json:"layered_prefill,omitempty"`
	SpecType         string     `json:"spec_type,omitempty"`
	SpecDraftModel   string     `json:"spec_draft_model,omitempty"`
	SpecDraftNMax    int        `json:"spec_draft_n_max,omitempty"`
	AltKV            string     `json:"alt_kv,omitempty"`
	AltDrafter       string     `json:"alt_drafter,omitempty"`
	AltKVResident    string     `json:"alt_kv_resident,omitempty"`
	// RelaxParity allows challengers that intentionally change KV numeric precision (e.g. basalt
	// --kv nvfp4 vs int8 vs fp16) to be scored on valid non-empty responses + finite timings
	// rather than requiring bit-identical greedy token digests across quantization precisions.
	RelaxParity bool     `json:"relax_parity,omitempty"`
	ExtraEnv    []string `json:"extra_env,omitempty"` // candidate-specific env delta saved into TuneEntry
}

// TuneCandidateOpts carries optional host, model, and drafter context used by
// GenerateTuneCandidatesWith to add link-budget MoE CPU-share, CPU-thread, and
// speculative-decoding challengers.
type TuneCandidateOpts struct {
	Hardware       probe.Hardware
	ExpertMiBLayer float64
	HasMTP         bool
	DraftPath      string
	DraftSpecType  string
	DraftBlockSize int
}

// TuneArmResult summarizes one candidate's measurements across Pass 1 and (if selected) Pass 2.
type TuneArmResult struct {
	Name        string       `json:"name"`
	Pass1       []TuneSample `json:"pass1,omitempty"`
	Pass2       []TuneSample `json:"pass2,omitempty"`
	PrefillTokS float64      `json:"prefill_tok_s,omitempty"`
	DecodeTokS  float64      `json:"decode_tok_s,omitempty"`
	ParityOK    bool         `json:"parity_ok"`
	Error       string       `json:"error,omitempty"`
}

// TuneReport is the complete outcome of an A/B-B/A calibration tournament.
type TuneReport struct {
	Key        TuneKey         `json:"key"`
	Winner     string          `json:"winner"`
	Reason     string          `json:"reason"`
	SpeedupPct float64         `json:"speedup_pct"`
	Entry      TuneEntry       `json:"entry"`
	OrderPass1 []string        `json:"order_pass1,omitempty"`
	OrderPass2 []string        `json:"order_pass2,omitempty"`
	Arms       []TuneArmResult `json:"arms"`
}

// TuneRunner executes one candidate configuration across TuneProbes at seed.
type TuneRunner interface {
	Run(ctx context.Context, cand TuneCandidate, seed int) ([]TuneSample, error)
}

// TuneRunnerFunc adapts a plain function into a TuneRunner.
type TuneRunnerFunc func(ctx context.Context, cand TuneCandidate, seed int) ([]TuneSample, error)

func (f TuneRunnerFunc) Run(ctx context.Context, cand TuneCandidate, seed int) ([]TuneSample, error) {
	return f(ctx, cand, seed)
}

// ValidSamples reports whether rows contains a complete set of finite, positive timings and
// 64-hex digests (used for KV-precision challengers with RelaxParity).
func ValidSamples(rows []TuneSample) bool {
	if len(rows) != len(TuneProbes) {
		return false
	}
	for _, r := range rows {
		if len(r.Digest) != 64 {
			return false
		}
		if math.IsNaN(r.DecodeMs) || math.IsInf(r.DecodeMs, 0) || r.DecodeMs <= 0 || r.DecodeMs >= 1e7 {
			return false
		}
		if math.IsNaN(r.PrefillMs) || math.IsInf(r.PrefillMs, 0) || r.PrefillMs < 0 || r.PrefillMs >= 1e7 {
			return false
		}
	}
	return true
}

// PairedSamples reports whether trial matches ref with identical 64-hex SHA-256 output digests
// on every synthetic probe and finite positive timings.
func PairedSamples(ref, trial []TuneSample) bool {
	if !ValidSamples(ref) || !ValidSamples(trial) {
		return false
	}
	for i := range ref {
		if ref[i].Digest != trial[i].Digest {
			return false
		}
	}
	return true
}

func sampleParityOK(ref, trial []TuneSample, relax bool) bool {
	if relax {
		return ValidSamples(ref) && ValidSamples(trial)
	}
	return PairedSamples(ref, trial)
}

func sumPrefillMs(rows []TuneSample) float64 {
	var total float64
	for _, r := range rows {
		total += r.PrefillMs
	}
	return total
}

func sumDecodeMs(rows []TuneSample) float64 {
	var total float64
	for _, r := range rows {
		total += r.DecodeMs
	}
	return total
}

func sumWallMs(rows []TuneSample) float64 {
	var total float64
	for _, r := range rows {
		total += r.PrefillMs + r.DecodeMs
	}
	return total
}

func pooledRates(passes ...[]TuneSample) (prefillTokS, decodeTokS float64) {
	var pTok, dTok int
	var pMs, dMs float64
	for _, rows := range passes {
		for _, r := range rows {
			pTok += r.PromptTokens
			pMs += r.PrefillMs
			dTok += r.PredictedTokens
			dMs += r.DecodeMs
		}
	}
	if pTok > 0 && pMs > 0 {
		prefillTokS = math.Round(float64(pTok)/(pMs/1000.0)*10) / 10
	}
	if dTok > 0 && dMs > 0 {
		decodeTokS = math.Round(float64(dTok)/(dMs/1000.0)*10) / 10
	}
	return prefillTokS, decodeTokS
}

func combinedDigest(rows []TuneSample) string {
	h := sha256.New()
	for _, r := range rows {
		h.Write([]byte(r.Digest))
		h.Write([]byte("\n"))
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// ChooseTuneWinner applies the strict A/B-B/A acceptance gate across two seeds with combined
// prefill+decode scoring (exact SHA-256 parity required for all named arms).
func ChooseTuneWinner(pass1, pass2 map[string][]TuneSample, names []string, minGainPct float64) (winner string, speedupPct float64, reason string) {
	cands := make([]TuneCandidate, len(names))
	for i, n := range names {
		cands[i] = TuneCandidate{Name: n}
	}
	w, sp, _, _, r := chooseTuneWinnerWith(pass1, pass2, cands, minGainPct)
	return w, sp, r
}

// chooseTuneWinnerWith applies the strict A/B-B/A acceptance gate across two seeds:
//  1. Exact SHA-256 digest parity on every probe in both seeds (or ValidSamples when RelaxParity is set).
//  2. Challenger does not regress decode on EITHER seed (max decode ratio <= 1.0) AND improves
//     joint prefill+decode wall time on BOTH seeds (max wall ratio < 1.0).
//  3. Best combined speedup (max of decode speedup and joint wall speedup) >= minGainPct (default 2.0%).
//  4. No single probe regresses in decode or joint wall time across pooled seeds.
//  5. Among qualifying challengers, the fastest combined prefill+decode wall time wins cleanly.
func chooseTuneWinnerWith(pass1, pass2 map[string][]TuneSample, cands []TuneCandidate, minGainPct float64) (winner string, speedupPct, prefillGainPct, wallGainPct float64, reason string) {
	if minGainPct <= 0 {
		minGainPct = defaultTuneMinGain
	}
	maxMeanRatio := 1.0 - minGainPct/100.0
	stock1, ok1 := pass1["stock"]
	stock2, ok2 := pass2["stock"]
	if !ok1 || !ok2 {
		return "stock", 0, 0, 0, "no challenger beat stock in pass 1"
	}

	bestName := "stock"
	bestWallRatio := 1.0
	bestDecodeRatio := 1.0
	bestPrefillRatio := 1.0
	bestEffRatio := 1.0
	lastReject := "no challenger met acceptance gate"

	for _, c := range cands {
		name := c.Name
		if name == "stock" {
			continue
		}
		cand1, okA := pass1[name]
		cand2, okB := pass2[name]
		if !okA || !okB {
			continue
		}
		if !sampleParityOK(stock1, cand1, c.RelaxParity) || !sampleParityOK(stock2, cand2, c.RelaxParity) {
			lastReject = fmt.Sprintf("%s failed SHA-256 output parity", name)
			continue
		}
		d1 := sumDecodeMs(cand1) / sumDecodeMs(stock1)
		d2 := sumDecodeMs(cand2) / sumDecodeMs(stock2)
		meanDecode := (d1 + d2) / 2.0

		w1 := sumWallMs(cand1) / sumWallMs(stock1)
		w2 := sumWallMs(cand2) / sumWallMs(stock2)
		meanWall := (w1 + w2) / 2.0

		if math.Max(d1, d2) > 1.0 {
			lastReject = fmt.Sprintf("%s did not win on both seeds (decode ratios %.4f, %.4f)", name, d1, d2)
			continue
		}
		// Joint prefill + decode wall-time gate: faster decode must never hide a slower prefill.
		if math.Max(w1, w2) >= 1.0 {
			lastReject = fmt.Sprintf("%s regressed joint prefill+decode wall time", name)
			continue
		}
		effRatio := math.Min(meanDecode, meanWall)
		if effRatio > maxMeanRatio {
			lastReject = fmt.Sprintf("%s speedup %.2f%% below %.1f%% threshold", name, (1.0-effRatio)*100.0, minGainPct)
			continue
		}

		perTaskWall := make([]float64, len(TuneProbes))
		maxTaskDecode := 0.0
		maxTaskWall := 0.0
		for i := range TuneProbes {
			td := (cand1[i].DecodeMs + cand2[i].DecodeMs) / (stock1[i].DecodeMs + stock2[i].DecodeMs)
			tw := (cand1[i].PrefillMs + cand1[i].DecodeMs + cand2[i].PrefillMs + cand2[i].DecodeMs) /
				(stock1[i].PrefillMs + stock1[i].DecodeMs + stock2[i].PrefillMs + stock2[i].DecodeMs)
			perTaskWall[i] = tw
			if td > maxTaskDecode {
				maxTaskDecode = td
			}
			if tw > maxTaskWall {
				maxTaskWall = tw
			}
		}
		sort.Float64s(perTaskWall)
		medianWall := perTaskWall[len(perTaskWall)/2]
		if len(perTaskWall)%2 == 0 {
			medianWall = (perTaskWall[len(perTaskWall)/2-1] + perTaskWall[len(perTaskWall)/2]) / 2.0
		}
		if maxTaskDecode > 1.0 || maxTaskWall > 1.0 || medianWall >= 1.0 {
			lastReject = fmt.Sprintf("%s regressed an individual workload (max decode %.4f, wall %.4f)", name, maxTaskDecode, maxTaskWall)
			continue
		}

		// Rank by best combined wall time (prefill + decode), tie-breaking on decode.
		if meanWall < bestWallRatio || (math.Abs(meanWall-bestWallRatio) < 1e-6 && meanDecode < bestDecodeRatio) {
			bestWallRatio = meanWall
			bestDecodeRatio = meanDecode
			bestEffRatio = effRatio
			bestName = name
			if sp1, sp2 := sumPrefillMs(stock1), sumPrefillMs(stock2); sp1 > 0 && sp2 > 0 {
				p1 := sumPrefillMs(cand1) / sp1
				p2 := sumPrefillMs(cand2) / sp2
				bestPrefillRatio = (p1 + p2) / 2.0
			}
		}
	}
	if bestName == "stock" {
		return "stock", 0, 0, 0, lastReject
	}
	gain := math.Round((1.0-bestEffRatio)*10000) / 100
	wallGain := math.Round((1.0-bestWallRatio)*10000) / 100
	prefillGain := math.Round((1.0-bestPrefillRatio)*10000) / 100
	decodeGain := math.Round((1.0-bestDecodeRatio)*10000) / 100
	return bestName, gain, prefillGain, wallGain, fmt.Sprintf("%s won both seeds (+%.2f%% decode, +%.2f%% wall, +%.2f%% prefill)", bestName, decodeGain, wallGain, prefillGain)
}

// RunTuneTournament executes the two-seed A/B -> B/A order-reversed tournament over candidates.
// Pass 1 (seed 42) runs "stock" first followed by each challenger. If any parity-matching
// challenger beats stock on combined prefill+decode wall time (without regressing decode) on
// Pass 1, Pass 2 (seed 73) runs the fastest qualifying challenger FIRST and "stock" SECOND to
// cancel thermal/boost drift.
func RunTuneTournament(ctx context.Context, key TuneKey, candidates []TuneCandidate, runner TuneRunner, minGainPct float64, logf func(string, ...any)) (TuneReport, error) {
	if len(candidates) == 0 || candidates[0].Name != "stock" {
		return TuneReport{}, errors.New("tune: candidates must begin with stock baseline")
	}
	if logf == nil {
		logf = func(string, ...any) {}
	}
	candByName := map[string]TuneCandidate{}
	for _, c := range candidates {
		candByName[c.Name] = c
	}

	pass1 := map[string][]TuneSample{}
	pass2 := map[string][]TuneSample{}
	errs := map[string]string{}
	var order1, order2 []string

	// Pass 1 (seed 42): stock first, then each challenger.
	for _, c := range candidates {
		if ctx.Err() != nil {
			return TuneReport{}, ctx.Err()
		}
		order1 = append(order1, c.Name)
		logf("tune pass 1 (seed %d): measuring %s", tuneSeedPass1, c.Name)
		rows, err := runner.Run(ctx, c, tuneSeedPass1)
		if err != nil {
			errs[c.Name] = err.Error()
			if c.Name == "stock" {
				return TuneReport{}, fmt.Errorf("tune: baseline stock failed: %w", err)
			}
			logf("tune pass 1: %s skipped (%v)", c.Name, err)
			continue
		}
		pass1[c.Name] = rows
	}

	stock1 := pass1["stock"]
	stock1Dec := sumDecodeMs(stock1)
	stock1Wall := sumWallMs(stock1)
	topChallenger := ""
	topWallMs := stock1Wall
	topDecMs := stock1Dec
	for _, c := range candidates[1:] {
		rows, ok := pass1[c.Name]
		if !ok {
			continue
		}
		if !sampleParityOK(stock1, rows, c.RelaxParity) {
			logf("tune pass 1: %s rejected (output digest mismatch)", c.Name)
			continue
		}
		decMs := sumDecodeMs(rows)
		wallMs := sumWallMs(rows)
		if decMs > stock1Dec || wallMs >= stock1Wall {
			continue
		}
		if wallMs < topWallMs || (math.Abs(wallMs-topWallMs) < 1e-6 && decMs < topDecMs) {
			topWallMs = wallMs
			topDecMs = decMs
			topChallenger = c.Name
		}
	}

	// Pass 2 (seed 73, REVERSED order: challenger FIRST, then stock).
	if topChallenger != "" {
		for _, name := range []string{topChallenger, "stock"} {
			if ctx.Err() != nil {
				return TuneReport{}, ctx.Err()
			}
			order2 = append(order2, name)
			logf("tune pass 2 (seed %d, reversed): measuring %s", tuneSeedPass2, name)
			rows, err := runner.Run(ctx, candByName[name], tuneSeedPass2)
			if err != nil {
				errs[name] = err.Error()
				logf("tune pass 2: %s failed: %v", name, err)
				continue
			}
			pass2[name] = rows
		}
	}

	winner, speedupPct, prefillGainPct, wallGainPct, reason := chooseTuneWinnerWith(pass1, pass2, candidates, minGainPct)
	basePre, baseDec := pooledRates(pass1["stock"], pass2["stock"])
	winPre, winDec := pooledRates(pass1[winner], pass2[winner])
	winCand := candByName[winner]

	entry := TuneEntry{
		Key:                 key,
		Runner:              string(winCand.Runner),
		Winner:              winner,
		SplitMode:           winCand.SplitMode,
		UBatch:              winCand.UBatch,
		Threads:             winCand.Threads,
		MoECacheMiB:         winCand.MoECacheMiB,
		MoECacheCPUShare:    winCand.MoECacheCPUShare,
		LayeredPrefill:      winCand.LayeredPrefill,
		SpecType:            winCand.SpecType,
		SpecDraftModel:      winCand.SpecDraftModel,
		SpecDraftNMax:       winCand.SpecDraftNMax,
		AltKV:               winCand.AltKV,
		AltDrafter:          winCand.AltDrafter,
		AltKVResident:       winCand.AltKVResident,
		Env:                 append([]string(nil), winCand.ExtraEnv...),
		PrefillTokS:         winPre,
		DecodeTokS:          winDec,
		BaselinePrefillTokS: basePre,
		BaselineTokS:        baseDec,
		SpeedupPct:          speedupPct,
		PrefillSpeedupPct:   prefillGainPct,
		WallSpeedupPct:      wallGainPct,
		ProbeDigest:         combinedDigest(pass1[winner]),
		TunedAt:             time.Now().UTC(),
	}
	if entry.PrefillTokS == 0 {
		entry.PrefillTokS = basePre
	}

	arms := make([]TuneArmResult, 0, len(candidates))
	for _, c := range candidates {
		p1, p2 := pass1[c.Name], pass2[c.Name]
		pre, dec := pooledRates(p1, p2)
		parity := false
		if c.Name == "stock" {
			parity = len(p1) == len(TuneProbes)
		} else if len(p1) > 0 {
			parity = sampleParityOK(stock1, p1, c.RelaxParity)
			if len(p2) > 0 && len(pass2["stock"]) > 0 {
				parity = parity && sampleParityOK(pass2["stock"], p2, c.RelaxParity)
			}
		}
		arms = append(arms, TuneArmResult{
			Name:        c.Name,
			Pass1:       p1,
			Pass2:       p2,
			PrefillTokS: pre,
			DecodeTokS:  dec,
			ParityOK:    parity,
			Error:       errs[c.Name],
		})
	}

	return TuneReport{
		Key:        key,
		Winner:     winner,
		Reason:     reason,
		SpeedupPct: speedupPct,
		Entry:      entry,
		OrderPass1: order1,
		OrderPass2: order2,
		Arms:       arms,
	}, nil
}

// GenerateTuneCandidates constructs the "stock" baseline plus targeted, hardware-safe
// challengers (ubatch sizes, multi-GPU split mode, layered-prefill toggle, MoE cache sizing,
// MoE cache CPU-share splits, CPU threads on offload, speculative decoding, and NVLink-only P2P).
func GenerateTuneCandidates(baseArgs, baseEnv []string, gpus []probe.GPU, shape fit.Shape, h *Help, headroomMiB int) []TuneCandidate {
	return GenerateTuneCandidatesWith(baseArgs, baseEnv, gpus, shape, h, headroomMiB, TuneCandidateOpts{})
}

// GenerateTuneCandidatesWith extends GenerateTuneCandidates with optional host link-budget
// MoE CPU-share splits, CPU thread challengers on partial MoE offload, and speculative-decoding
// challengers (ngram-mod, draft-dflash2, draft-dflash, draft-dspark, draft-eagle3, draft-mtp +
// --spec-draft-n-max sweep) while always keeping the no-spec "stock" baseline in the tournament.
func GenerateTuneCandidatesWith(baseArgs, baseEnv []string, gpus []probe.GPU, shape fit.Shape, h *Help, headroomMiB int, opts TuneCandidateOpts) []TuneCandidate {
	var known map[string]bool
	if h != nil {
		known = h.Flags
	}
	stockUB := activeIntFlag(baseArgs, "-ub", "--ubatch-size")
	if stockUB == 0 {
		stockUB = 512
	}
	batch := activeIntFlag(baseArgs, "-b", "--batch-size")
	if batch == 0 {
		batch = 4096
	}
	stockThreads := activeIntFlag(baseArgs, "-t", "--threads")
	stockSplit := effectiveSplitMode(baseArgs, h)
	stockMoECache := activeIntFlag(baseArgs, "--moe-cache-mib", "--moe-cache-mib")
	stockLayered := hasExactFlag(baseArgs, "--layered-prefill")
	stockShareVal, hasStockShare := activeFloatFlag(baseArgs, "--moe-cache-cpu-share")
	if !hasStockShare && stockMoECache > 0 {
		stockShareVal = shape.MoeCacheCPUShare
	}

	stock := TuneCandidate{
		Name:        "stock",
		Runner:      RunnerLlama,
		Args:        append([]string(nil), baseArgs...),
		Env:         append([]string(nil), baseEnv...),
		SplitMode:   stockSplit,
		UBatch:      stockUB,
		Threads:     stockThreads,
		MoECacheMiB: stockMoECache,
	}
	if stockMoECache > 0 && (hasStockShare || shape.MoeCacheCPUShare > 0) {
		v := stockShareVal
		stock.MoECacheCPUShare = &v
	}
	if stockLayered {
		t := true
		stock.LayeredPrefill = &t
	}
	out := []TuneCandidate{stock}

	// 1. Microbatch challengers (512 / 1024 / 2048 up to active -b).
	if known == nil || has(known, "-ub", "--ubatch-size") {
		for _, ub := range []int{512, 1024, 2048} {
			if ub == stockUB || ub > batch {
				continue
			}
			cArgs := replaceOrAddFlag(baseArgs, []string{"-ub", strconv.Itoa(ub)}, h)
			out = append(out, TuneCandidate{
				Name:             fmt.Sprintf("ubatch-%d", ub),
				Runner:           RunnerLlama,
				Args:             cArgs,
				Env:              append([]string(nil), baseEnv...),
				SplitMode:        stockSplit,
				UBatch:           ub,
				Threads:          stockThreads,
				MoECacheMiB:      stockMoECache,
				MoECacheCPUShare: stock.MoECacheCPUShare,
				LayeredPrefill:   stock.LayeredPrefill,
			})
		}
	}

	// 2. Multi-GPU split mode challenger (tensor <-> layer) when supported and no MoE cache conflict.
	if len(gpus) > 1 && stockMoECache == 0 && helpSupportsTensorSplit(h) {
		altSplit := "layer"
		if stockSplit == "layer" {
			altSplit = "tensor"
		}
		if altSplit != stockSplit && stockSplit != "" {
			cArgs := mergeMindArgs(baseArgs, []string{"--split-mode", altSplit}, h)
			out = append(out, TuneCandidate{
				Name:           "split-" + altSplit,
				Runner:         RunnerLlama,
				Args:           cArgs,
				Env:            append([]string(nil), baseEnv...),
				SplitMode:      altSplit,
				UBatch:         stockUB,
				Threads:        stockThreads,
				LayeredPrefill: stock.LayeredPrefill,
			})
		}
	}

	// 3. Layered-prefill toggle when the build supports both spellings.
	if known != nil && known["--layered-prefill"] && known["--no-layered-prefill"] {
		want := !stockLayered
		flag := "--no-layered-prefill"
		name := "no-layered-prefill"
		if want {
			flag = "--layered-prefill"
			name = "layered-prefill"
		}
		lp := want
		cArgs := mergeMindArgs(baseArgs, []string{flag}, h)
		out = append(out, TuneCandidate{
			Name:             name,
			Runner:           RunnerLlama,
			Args:             cArgs,
			Env:              append([]string(nil), baseEnv...),
			SplitMode:        stockSplit,
			UBatch:           stockUB,
			Threads:          stockThreads,
			MoECacheMiB:      stockMoECache,
			MoECacheCPUShare: stock.MoECacheCPUShare,
			LayeredPrefill:   &lp,
		})
	}

	// 4. MoE GPU cache budget challengers on partial CPU-MoE runs (non-tensor split).
	nCpuMoe := effectiveNCpuMoe(baseArgs, h)
	if nCpuMoe == 0 {
		nCpuMoe = shape.NCpuMoe
	}
	if nCpuMoe > 0 && known != nil && known["--moe-cache-mib"] && stockSplit != "tensor" {
		avail := headroomMiB - 768
		var budgets []int
		if stockMoECache > 0 {
			budgets = append(budgets, 0) // test disabling cache
			if smaller := (stockMoECache * 3 / 4) / 64 * 64; smaller >= 128 && smaller != stockMoECache {
				budgets = append(budgets, smaller)
			}
			if avail >= 256 {
				if bigger := (stockMoECache + min(avail/2, 1024)) / 64 * 64; bigger > stockMoECache {
					budgets = append(budgets, bigger)
				}
			}
		} else {
			for _, pct := range []int{45, 75} {
				if avail < 256 {
					break
				}
				b := (avail * pct / 100) / 64 * 64
				if b >= 128 && b != stockMoECache {
					budgets = append(budgets, b)
				}
			}
		}
		seenB := map[int]bool{stockMoECache: true}
		for _, b := range budgets {
			if seenB[b] {
				continue
			}
			seenB[b] = true
			var cArgs []string
			var name string
			mcVal := b
			if b == 0 {
				cArgs = mergeMindArgs(baseArgs, []string{"--moe-cache-mib", "0"}, h)
				name = "moecache-off"
				mcVal = -1
			} else {
				cArgs = mergeMindArgs(baseArgs, []string{"--moe-cache-mib", strconv.Itoa(b)}, h)
				name = fmt.Sprintf("moecache-%d", b)
			}
			out = append(out, TuneCandidate{
				Name:             name,
				Runner:           RunnerLlama,
				Args:             cArgs,
				Env:              append([]string(nil), baseEnv...),
				SplitMode:        stockSplit,
				UBatch:           stockUB,
				Threads:          stockThreads,
				MoECacheMiB:      mcVal,
				MoECacheCPUShare: stock.MoECacheCPUShare,
				LayeredPrefill:   stock.LayeredPrefill,
			})
		}
	}

	// 4b. MoE cache CPU-share challengers on partial CPU-MoE runs when --moe-cache-cpu-share is supported.
	// Sweeps GPU-only (0.00), balanced (0.25 / 0.50), higher CPU share (0.75), plus any distinct
	// link-budget recommendation so partial-offload frames calibrate the optimal host/PCIe split.
	if nCpuMoe > 0 && stockMoECache > 0 && known != nil && known["--moe-cache-cpu-share"] && stockSplit != "tensor" {
		shares := []float64{0.00, 0.25, 0.50, 0.75}
		if len(gpus) > 0 {
			if rec, ok := plan.RecommendedMoECacheCPUShare(opts.Hardware, gpus[0], stockMoECache, nCpuMoe, opts.ExpertMiBLayer); ok {
				distinct := true
				for _, s := range shares {
					if math.Abs(s-rec) < 0.08 {
						distinct = false
						break
					}
				}
				if distinct {
					shares = append(shares, rec)
				}
			}
		}
		for _, sh := range shares {
			if math.Abs(sh-stockShareVal) < 0.05 {
				continue
			}
			val := math.Round(sh*100) / 100
			cArgs := withMoECacheCPUShare(baseArgs, val, h)
			out = append(out, TuneCandidate{
				Name:             fmt.Sprintf("moeshare-%02d", int(math.Round(val*100))),
				Runner:           RunnerLlama,
				Args:             cArgs,
				Env:              append([]string(nil), baseEnv...),
				SplitMode:        stockSplit,
				UBatch:           stockUB,
				Threads:          stockThreads,
				MoECacheMiB:      stockMoECache,
				MoECacheCPUShare: &val,
				LayeredPrefill:   stock.LayeredPrefill,
			})
		}
	}

	// 4c. CPU thread challengers (-t physical-core vs half-physical-core) on partial MoE offload.
	if nCpuMoe > 0 && (known == nil || has(known, "-t", "--threads")) {
		phys := opts.Hardware.PhysicalCores
		if phys <= 0 && opts.Hardware.Cores > 0 {
			phys = max(1, opts.Hardware.Cores/2)
		}
		if phys >= 4 {
			half := max(4, phys/2)
			seenT := map[int]bool{stockThreads: true}
			for _, th := range []int{phys, half} {
				if th <= 0 || seenT[th] {
					continue
				}
				seenT[th] = true
				cArgs := mergeMindArgs(baseArgs, []string{"-t", strconv.Itoa(th)}, h)
				out = append(out, TuneCandidate{
					Name:             fmt.Sprintf("threads-%d", th),
					Runner:           RunnerLlama,
					Args:             cArgs,
					Env:              append([]string(nil), baseEnv...),
					SplitMode:        stockSplit,
					UBatch:           stockUB,
					Threads:          th,
					MoECacheMiB:      stockMoECache,
					MoECacheCPUShare: stock.MoECacheCPUShare,
					LayeredPrefill:   stock.LayeredPrefill,
				})
			}
		}
	}

	// 5. Speculative decoding tournament (always keeping no-spec "stock" in the tournament):
	//    - zero-VRAM ngram-mod lookup when supported;
	//    - external drafter (draft-dflash2 / draft-dflash / draft-dspark / draft-eagle3) when present;
	//    - built-in MTP head (draft-mtp) independently when present so dual-capable models test both!
	if helpSupportsSpecType(h, "ngram-mod") && !hasExactFlag(baseArgs, "--spec-type") {
		cArgs := mergeMindArgs(baseArgs, []string{"--spec-type", "ngram-mod"}, h)
		out = append(out, TuneCandidate{
			Name:             "spec-ngram-mod",
			Runner:           RunnerLlama,
			Args:             cArgs,
			Env:              append([]string(nil), baseEnv...),
			SplitMode:        stockSplit,
			UBatch:           stockUB,
			Threads:          stockThreads,
			MoECacheMiB:      stockMoECache,
			MoECacheCPUShare: stock.MoECacheCPUShare,
			LayeredPrefill:   stock.LayeredPrefill,
			SpecType:         "ngram-mod",
		})
	}
	if opts.DraftPath != "" {
		specType := strings.TrimSpace(opts.DraftSpecType)
		if specType == "" {
			if _, meta, err := readDraftHeader(opts.DraftPath); err == nil {
				specType = meta.DetectedSpecType
				if opts.DraftBlockSize == 0 && meta.BlockSize > 0 {
					opts.DraftBlockSize = meta.BlockSize
				}
			}
		}
		if specType != "" && helpSupportsSpecType(h, specType) && helpSupportsDraftModel(h) {
			// When stock already fills free VRAM with --moe-cache-mib, trim the MoE cache
			// by the external drafter's weights + compute/KV headroom so the draft trial
			// fits cleanly instead of OOMing at load time.
			draftMoECache := stockMoECache
			if stockMoECache > 0 {
				var draftFileMiB int
				if fi, err := os.Stat(opts.DraftPath); err == nil && fi.Size() > 0 {
					draftFileMiB = int((fi.Size() + (1<<20) - 1) >> 20)
				}
				overhead := ((draftFileMiB + 1024 + 255) / 256) * 256
				if stockMoECache-overhead >= 1024 {
					draftMoECache = stockMoECache - overhead
				} else {
					draftMoECache = 0
				}
			}
			nMaxList := specNMaxSweep(specType, opts.DraftBlockSize, h)
			for _, nMax := range nMaxList {
				extra := []string{"--spec-type", specType, "--spec-draft-model", opts.DraftPath}
				name := "spec-" + specType
				if nMax > 0 {
					extra = append(extra, "--spec-draft-n-max", strconv.Itoa(nMax))
					name = fmt.Sprintf("spec-%s-n%d", specType, nMax)
				}
				mcVal := stockMoECache
				if draftMoECache != stockMoECache {
					extra = append(extra, "--moe-cache-mib", strconv.Itoa(draftMoECache))
					if draftMoECache == 0 {
						mcVal = -1
					} else {
						mcVal = draftMoECache
					}
				}
				cArgs := mergeMindArgs(baseArgs, extra, h)
				out = append(out, TuneCandidate{
					Name:             name,
					Runner:           RunnerLlama,
					Args:             cArgs,
					Env:              append([]string(nil), baseEnv...),
					SplitMode:        stockSplit,
					UBatch:           stockUB,
					Threads:          stockThreads,
					MoECacheMiB:      mcVal,
					MoECacheCPUShare: stock.MoECacheCPUShare,
					LayeredPrefill:   stock.LayeredPrefill,
					SpecType:         specType,
					SpecDraftModel:   opts.DraftPath,
					SpecDraftNMax:    nMax,
					RelaxParity:      true,
				})
			}
		}
	}
	if opts.HasMTP && helpSupportsSpecType(h, "draft-mtp") {
		nMaxList := specNMaxSweep("draft-mtp", 0, h)
		for _, nMax := range nMaxList {
			extra := []string{"--spec-type", "draft-mtp"}
			name := "spec-draft-mtp"
			if nMax > 0 {
				extra = append(extra, "--spec-draft-n-max", strconv.Itoa(nMax))
				name = fmt.Sprintf("spec-draft-mtp-n%d", nMax)
			}
			cArgs := mergeMindArgs(baseArgs, extra, h)
			out = append(out, TuneCandidate{
				Name:             name,
				Runner:           RunnerLlama,
				Args:             cArgs,
				Env:              append([]string(nil), baseEnv...),
				SplitMode:        stockSplit,
				UBatch:           stockUB,
				Threads:          stockThreads,
				MoECacheMiB:      stockMoECache,
				MoECacheCPUShare: stock.MoECacheCPUShare,
				LayeredPrefill:   stock.LayeredPrefill,
				SpecType:         "draft-mtp",
				SpecDraftNMax:    nMax,
			})
		}
	}

	// 6. NVLink P2P challenger ONLY when bidirectional NVLink is confirmed across all GPUs.
	if len(gpus) > 1 && probe.AnalyzeTopology(gpus).AllNVLink {
		altVal := "0"
		name := "p2p-off"
		if !hasEnvValue(baseEnv, "GGML_CUDA_P2P", "1") {
			altVal = "1"
			name = "p2p-on"
		}
		envDelta := []string{"GGML_CUDA_P2P=" + altVal}
		out = append(out, TuneCandidate{
			Name:           name,
			Runner:         RunnerLlama,
			Args:           append([]string(nil), baseArgs...),
			Env:            withEnvOverride(baseEnv, "GGML_CUDA_P2P", altVal),
			SplitMode:      stockSplit,
			UBatch:         stockUB,
			Threads:        stockThreads,
			MoECacheMiB:    stockMoECache,
			LayeredPrefill: stock.LayeredPrefill,
			ExtraEnv:       envDelta,
		})
	}

	return out
}

// GenerateAltTuneCandidates builds the "stock" baseline and backend-specific challengers for
// basalt (NVIDIA Blackwell sm_120+) or tempest (AMD RDNA 2-4):
//   - --kv (nvfp4 / int8 / fp8 / fp16, gated by pack architecture and --help; runtime rejections skip cleanly)
//   - --drafter (dmtp / dflash2 / mtp when advertised by --help)
//   - --kv-resident (ONLY when compatible with the pack architecture and --help; never auto on qwen4exp/mistral5)
func GenerateAltTuneCandidates(
	kind RunnerKind,
	modelPath, host string,
	shape fit.Shape,
	gpuCount, vramMiB int,
	kvTier settings.KVTier,
	kvCacheDir string,
	baseEnv []string,
	h *AltHelp,
) []TuneCandidate {
	baseArgs, _ := BuildAltBackendArgs(kind, modelPath, host, 0, "tune", shape, gpuCount, vramMiB, kvTier, kvCacheDir, nil, h)
	stockKV := activeStringFlag(baseArgs, "--kv")
	stockDrafter := activeStringFlag(baseArgs, "--drafter")
	stockRes := activeStringFlag(baseArgs, "--kv-resident")
	packArch := readBasaltPackArch(modelPath)

	stock := TuneCandidate{
		Name:          "stock",
		Runner:        kind,
		Args:          append([]string(nil), baseArgs...),
		Env:           append([]string(nil), baseEnv...),
		AltKV:         stockKV,
		AltDrafter:    stockDrafter,
		AltKVResident: stockRes,
	}
	out := []TuneCandidate{stock}

	setAlt := func(in []string, flag, val string) []string {
		return applyAltTuneEntry(append([]string(nil), in...), kind, modelPath, TuneEntry{
			AltKV:         pickIf(flag == "--kv", val),
			AltDrafter:    pickIf(flag == "--drafter", val),
			AltKVResident: pickIf(flag == "--kv-resident", val),
		}, nil, h)
	}

	// 1. KV format challengers (--kv nvfp4 / int8 / fp8 / fp16).
	if h != nil && h.Has("--kv") {
		var kvPool []string
		switch {
		case strings.Contains(packArch, "deepseek"), strings.Contains(packArch, "ernie"):
			kvPool = []string{"fp8", "fp16"}
		case strings.Contains(packArch, "mistral"):
			kvPool = []string{"fp8", "int8"}
		case kind == RunnerBasalt:
			kvPool = []string{"nvfp4", "int8", "fp16"}
		default:
			kvPool = []string{"int8", "fp8", "fp16"}
		}
		for _, kvFmt := range kvPool {
			if kvFmt == stockKV || !h.helpMentionsKVFormat(kvFmt) {
				continue
			}
			out = append(out, TuneCandidate{
				Name:          "kv-" + kvFmt,
				Runner:        kind,
				Args:          setAlt(baseArgs, "--kv", kvFmt),
				Env:           append([]string(nil), baseEnv...),
				AltKV:         kvFmt,
				AltDrafter:    stockDrafter,
				AltKVResident: stockRes,
				RelaxParity:   true,
			})
		}
	}

	// 2. Native drafter challengers (--drafter dmtp / dflash2 / mtp).
	if h != nil && h.Has("--drafter") {
		for _, dr := range []string{"dmtp", "dflash2", "mtp"} {
			if dr == stockDrafter {
				continue
			}
			out = append(out, TuneCandidate{
				Name:          "drafter-" + dr,
				Runner:        kind,
				Args:          setAlt(baseArgs, "--drafter", dr),
				Env:           append([]string(nil), baseEnv...),
				AltKV:         stockKV,
				AltDrafter:    dr,
				AltKVResident: stockRes,
				RelaxParity:   true,
			})
		}
	}

	// 3. --kv-resident challengers ONLY when supported by the model architecture and --help.
	// Never try `--kv-resident auto` on qwen4exp or mistral5 (which explicitly refuse it).
	if h != nil && h.Has("--kv-resident") {
		var resPool []string
		switch {
		case strings.Contains(packArch, "museglimmer"):
			resPool = []string{"auto", "host"}
		case strings.Contains(packArch, "mistral5"):
			resPool = []string{"host"}
		case strings.Contains(packArch, "qwen4"):
			if shape.CtxPerSlot >= 24576 {
				resPool = []string{"20480"}
			}
		default:
			if strings.Contains(strings.ToLower(h.Raw), "host") {
				resPool = []string{"host"}
			}
		}
		for _, rv := range resPool {
			if rv == stockRes {
				continue
			}
			out = append(out, TuneCandidate{
				Name:          "kvres-" + rv,
				Runner:        kind,
				Args:          setAlt(baseArgs, "--kv-resident", rv),
				Env:           append([]string(nil), baseEnv...),
				AltKV:         stockKV,
				AltDrafter:    stockDrafter,
				AltKVResident: rv,
				RelaxParity:   true,
			})
		}
	}

	return out
}

func pickIf(cond bool, val string) string {
	if cond {
		return val
	}
	return ""
}

func activeStringFlag(args []string, flag string) string {
	t := normFlag(flag)
	val := ""
	for i := 0; i < len(args); i++ {
		tok := normFlag(args[i])
		if k := strings.Index(tok, "="); k >= 0 {
			if tok[:k] == t {
				val = args[i][k+1:]
			}
		} else if tok == t && i+1 < len(args) {
			val = args[i+1]
			i++
		}
	}
	return val
}

func activeIntFlag(args []string, short, long string) int {
	val := 0
	for i := 0; i+1 < len(args); i++ {
		if args[i] == short || args[i] == long {
			if n, err := strconv.Atoi(args[i+1]); err == nil {
				val = n
			}
		}
	}
	return val
}

func activeFloatFlag(args []string, name string) (float64, bool) {
	var val float64
	found := false
	for i := 0; i+1 < len(args); i++ {
		if args[i] == name {
			if f, err := strconv.ParseFloat(args[i+1], 64); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
				val = f
				found = true
			}
		}
	}
	return val, found
}

// specNMaxSweep chooses the --spec-draft-n-max sweep values for a speculative decoding challenger.
// Returns []int{0} when the binary's --help does not advertise --spec-draft-n-max.
func specNMaxSweep(specType string, blockSize int, h *Help) []int {
	if h != nil && !h.Has("--spec-draft-n-max") {
		return []int{0}
	}
	if catalog.IsBlockDiffusionDraft(specType) {
		if blockSize >= 4 && blockSize <= 32 {
			out := []int{}
			for _, v := range []int{2, 4, blockSize, blockSize * 2} {
				if v >= 2 && v <= 32 && !containsInt(out, v) {
					out = append(out, v)
				}
			}
			return out
		}
		return []int{2, 4, 8, 16}
	}
	if specType == "draft-mtp" {
		return []int{2, 4, 8}
	}
	return []int{2, 4, 8}
}

func containsInt(list []int, v int) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

func hasExactFlag(args []string, flag string) bool {
	for _, a := range args {
		if a == flag {
			return true
		}
	}
	return false
}

func replaceOrAddFlag(args, flagPair []string, h *Help) []string {
	return mergeMindArgs(args, flagPair, h)
}

func hasEnvValue(env []string, key, want string) bool {
	prefix := key + "="
	for _, e := range env {
		if strings.HasPrefix(e, prefix) {
			return strings.TrimPrefix(e, prefix) == want
		}
	}
	return false
}

func withEnvOverride(env []string, key, val string) []string {
	prefix := key + "="
	out := make([]string, 0, len(env)+1)
	for _, e := range env {
		if !strings.HasPrefix(e, prefix) {
			out = append(out, e)
		}
	}
	return append(out, prefix+val)
}

// LlamaTuneRunner launches an isolated llama-server process per trial on an ephemeral port,
// waits event-driven for readiness (stdout listening line + /health), runs warmup + probes,
// and tears the process down cleanly.
type LlamaTuneRunner struct {
	Bin          string
	LogDir       string
	LoadTimeout  time.Duration
	ReqTimeout   time.Duration
	PromptTokens int
	MaxTokens    int
}

func (r *LlamaTuneRunner) Run(ctx context.Context, cand TuneCandidate, seed int) ([]TuneSample, error) {
	if r.Bin == "" {
		return nil, errors.New("tune runner: no llama-server binary configured")
	}
	loadTimeout := r.LoadTimeout
	if loadTimeout <= 0 {
		loadTimeout = 3 * time.Minute
	}
	reqTimeout := r.ReqTimeout
	if reqTimeout <= 0 {
		reqTimeout = 2 * time.Minute
	}
	maxTokens := r.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultTuneTokens
	}
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	args := mergeMindArgs(cand.Args, []string{"--host", "127.0.0.1", "--port", strconv.Itoa(port)}, nil)
	logDir := r.LogDir
	if logDir == "" {
		logDir = os.TempDir()
	}
	_ = os.MkdirAll(logDir, 0o755)
	logPath := filepath.Join(logDir, fmt.Sprintf("tune-%s-s%d-%d.log", cand.Name, seed, port))
	sink, err := lifecycle.OpenLog(logPath)
	if err != nil {
		return nil, err
	}
	defer func() {
		sink.Close()
		_ = os.Remove(logPath)
	}()

	grp := lifecycle.NewGroup()
	defer grp.KillAll()

	baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)
	healthClient := &http.Client{Timeout: 5 * time.Second}
	readyCh := make(chan struct{})
	var readyOnce sync.Once
	markReady := func() { readyOnce.Do(func() { close(readyCh) }) }

	silentCh := make(chan struct{})
	// watchdog for silence: a probe server that prints nothing for LoadTimeout while loading has hung
	quiet := host.NewSilence(loadTimeout, func() { close(silentCh) })
	defer quiet.Stop()

	var listening bool
	asking := make(chan struct{}, 1)
	probeHealth := func() {
		select {
		case <-readyCh:
			return
		default:
		}
		select {
		case asking <- struct{}{}:
			go func() {
				defer func() { <-asking }()
				resp, err := healthClient.Get(baseURL + "/health")
				if err == nil {
					io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
					if resp.StatusCode == 200 {
						quiet.Stop()
						markReady()
					}
				}
			}()
		default:
		}
	}
	var rqMu sync.Mutex
	var rq *host.Silence
	armReadyQuiet := func() {
		// watchdog for silence: after 2s of quiet following any log line, probe /health once in case the listening line preceded readiness
		rq = host.NewSilence(2*time.Second, func() {
			rqMu.Lock()
			rq = nil
			rqMu.Unlock()
			probeHealth()
		})
	}
	defer func() {
		rqMu.Lock()
		if rq != nil {
			rq.Stop()
		}
		rqMu.Unlock()
	}()
	sink.OnLine(func(l string) {
		quiet.Heard()
		if !listening && saysListening(l) {
			listening = true
		}
		rqMu.Lock()
		if rq == nil {
			armReadyQuiet()
		} else {
			rq.Heard()
		}
		rqMu.Unlock()
		if listening {
			probeHealth()
		}
	})

	proc, err := grp.Launch(lifecycle.Spec{
		Name: "llama-server-tune",
		Path: r.Bin,
		Args: args,
		Dir:  filepath.Dir(r.Bin),
		Env:  llamaEnv(r.Bin, cand.Env),
		Log:  sink,
	})
	if err != nil {
		return nil, err
	}
	defer proc.Stop(10 * time.Second)

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-silentCh:
		return nil, fmt.Errorf("probe server timed out after %s without output", loadTimeout)
	case <-proc.Done():
		return nil, fmt.Errorf("probe server exited while loading: %s", lastLine(proc.Tail()))
	case <-readyCh:
	}

	httpClient := &http.Client{Timeout: reqTimeout}
	// Untimed warmup so CUDA graphs and memory pools settle before timed samples.
	if _, err := probeChatOnce(ctx, httpClient, baseURL, tuneWarmupPrompt, 24, seed); err != nil {
		return nil, fmt.Errorf("warmup failed: %w", err)
	}
	probes := buildTuneProbes(r.PromptTokens)
	samples := make([]TuneSample, 0, len(probes))
	for i, prompt := range probes {
		s, err := probeChatOnce(ctx, httpClient, baseURL, prompt, maxTokens, seed)
		if err != nil {
			return nil, fmt.Errorf("probe %d failed: %w", i, err)
		}
		s.Task = i
		samples = append(samples, s)
	}
	return samples, nil
}

// AltTuneRunner launches an isolated basalt or tempest process per trial on an ephemeral port,
// injects CUDA 13 runtime libs (for basalt) or ROCm device pinning (for tempest), waits
// event-driven for readiness, runs warmup + synthetic probes, and tears down cleanly.
type AltTuneRunner struct {
	Kind         RunnerKind
	Bin          string
	DataDir      string
	LogDir       string
	CUDAUUIDs    []string
	AMDIndices   []int
	LoadTimeout  time.Duration
	ReqTimeout   time.Duration
	PromptTokens int
	MaxTokens    int
}

func (r *AltTuneRunner) Run(ctx context.Context, cand TuneCandidate, seed int) ([]TuneSample, error) {
	if r.Bin == "" {
		return nil, fmt.Errorf("tune runner: no %s binary configured", r.Kind)
	}
	loadTimeout := r.LoadTimeout
	if loadTimeout <= 0 {
		loadTimeout = 3 * time.Minute
	}
	reqTimeout := r.ReqTimeout
	if reqTimeout <= 0 {
		reqTimeout = 2 * time.Minute
	}
	maxTokens := r.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultTuneTokens
	}
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	args := replaceAltFlag(cand.Args, "--host", "127.0.0.1")
	args = replaceAltFlag(args, "--port", strconv.Itoa(port))
	allowUnloaded := argsContainFlag(args, "--lazy")

	logDir := r.LogDir
	if logDir == "" {
		logDir = os.TempDir()
	}
	_ = os.MkdirAll(logDir, 0o755)
	logPath := filepath.Join(logDir, fmt.Sprintf("tune-%s-%s-s%d-%d.log", r.Kind, cand.Name, seed, port))
	sink, err := lifecycle.OpenLog(logPath)
	if err != nil {
		return nil, err
	}
	defer func() {
		sink.Close()
		_ = os.Remove(logPath)
	}()

	grp := lifecycle.NewGroup()
	defer grp.KillAll()

	baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)
	healthClient := &http.Client{Timeout: 5 * time.Second}
	readyCh := make(chan struct{})
	var readyOnce sync.Once
	markReady := func() { readyOnce.Do(func() { close(readyCh) }) }

	silentCh := make(chan struct{})
	// watchdog for silence: an alt probe server silent for LoadTimeout while loading has hung
	quiet := host.NewSilence(loadTimeout, func() { close(silentCh) })
	defer quiet.Stop()

	var listening bool
	asking := make(chan struct{}, 1)
	probeHealth := func() {
		select {
		case <-readyCh:
			return
		default:
		}
		select {
		case asking <- struct{}{}:
			go func() {
				defer func() { <-asking }()
				if altBackendHealthy(healthClient, baseURL, allowUnloaded) {
					quiet.Stop()
					markReady()
				}
			}()
		default:
		}
	}
	var rqMu sync.Mutex
	var rq *host.Silence
	armReadyQuiet := func() {
		// watchdog for silence: after 500ms of quiet following any log line, probe /health once
		rq = host.NewSilence(500*time.Millisecond, func() {
			rqMu.Lock()
			rq = nil
			rqMu.Unlock()
			probeHealth()
		})
	}
	defer func() {
		rqMu.Lock()
		if rq != nil {
			rq.Stop()
		}
		rqMu.Unlock()
	}()
	sink.OnLine(func(l string) {
		quiet.Heard()
		if !listening && saysAltListening(l) {
			listening = true
		}
		rqMu.Lock()
		if rq == nil {
			armReadyQuiet()
		} else {
			rq.Heard()
		}
		rqMu.Unlock()
		if listening {
			probeHealth()
		}
	})

	env := altBackendEnv(r.Kind, r.DataDir, cand.Env, r.CUDAUUIDs, r.AMDIndices)
	proc, err := grp.Launch(lifecycle.Spec{
		Name: fmt.Sprintf("%s-tune", r.Kind),
		Path: r.Bin,
		Args: args,
		Dir:  filepath.Dir(r.Bin),
		Env:  env,
		Log:  sink,
	})
	if err != nil {
		return nil, err
	}
	defer proc.Stop(10 * time.Second)

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-silentCh:
		return nil, fmt.Errorf("%s probe server timed out after %s without output", r.Kind, loadTimeout)
	case <-proc.Done():
		return nil, fmt.Errorf("%s exited while loading: %s", r.Kind, lastLine(proc.Tail()))
	case <-readyCh:
	}

	httpClient := &http.Client{Timeout: reqTimeout}
	if _, err := probeChatOnce(ctx, httpClient, baseURL, tuneWarmupPrompt, 24, seed); err != nil {
		return nil, fmt.Errorf("warmup failed: %w", err)
	}
	probes := buildTuneProbes(r.PromptTokens)
	samples := make([]TuneSample, 0, len(probes))
	for i, prompt := range probes {
		s, err := probeChatOnce(ctx, httpClient, baseURL, prompt, maxTokens, seed)
		if err != nil {
			return nil, fmt.Errorf("probe %d failed: %w", i, err)
		}
		s.Task = i
		samples = append(samples, s)
	}
	return samples, nil
}

func replaceAltFlag(in []string, flag, val string) []string {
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

func probeChatOnce(ctx context.Context, client *http.Client, baseURL, prompt string, maxTokens, seed int) (TuneSample, error) {
	payload := map[string]any{
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
		"max_tokens":   maxTokens,
		"temperature":  0,
		"seed":         seed,
		"stream":       false,
		"cache_prompt": false,
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return TuneSample{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	t0 := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return TuneSample{}, err
	}
	raw, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	elapsedMs := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		return TuneSample{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return TuneSample{}, fmt.Errorf("http %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
		Timings struct {
			PromptN     int     `json:"prompt_n"`
			PromptMs    float64 `json:"prompt_ms"`
			PredictedN  int     `json:"predicted_n"`
			PredictedMs float64 `json:"predicted_ms"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return TuneSample{}, err
	}
	if len(parsed.Choices) == 0 {
		return TuneSample{}, errors.New("empty choices in completion response")
	}
	content := parsed.Choices[0].Message.Content
	sum := sha256.Sum256([]byte(content))
	pTok := parsed.Timings.PromptN
	if pTok <= 0 {
		pTok = parsed.Usage.PromptTokens
	}
	dTok := parsed.Timings.PredictedN
	if dTok <= 0 {
		dTok = parsed.Usage.CompletionTokens
	}
	pMs := parsed.Timings.PromptMs
	dMs := parsed.Timings.PredictedMs
	if dMs <= 0 {
		dMs = math.Max(elapsedMs-pMs, 0.001)
	}
	return TuneSample{
		Digest:          hex.EncodeToString(sum[:]),
		PromptTokens:    pTok,
		PredictedTokens: dTok,
		PrefillMs:       math.Round(pMs*1000) / 1000,
		DecodeMs:        math.Round(dMs*1000) / 1000,
	}, nil
}

// TuneRequest configures an on-demand `easy-engine tune` calibration run.
type TuneRequest struct {
	Model        string
	Path         string
	Backend      string // "" | "auto" | "llama" | "basalt" | "tempest"
	BackendBin   string // optional explicit basalt / tempest binary path
	DraftPath    string
	SpecType     string
	Cards        []int
	Slots        int
	CtxPerSlot   int
	KVType       string
	PromptTokens int // 0 = fast default probes; >0 = realistic padded prompt depth
	MaxTokens    int
	MinGainPct   float64
	Logf         func(string, ...any)
	Runner       TuneRunner // optional override for tests
}

// Tune runs an isolated A/B-B/A parity-gated calibration for req (supporting both llama-server
// and basalt/tempest), persists the winner into <DataDir>/tune.json, and records calibrated
// prefill/decode rates into state.json's calibration book.
func (s *Supervisor) Tune(ctx context.Context, req TuneRequest) (TuneReport, error) {
	if req.Slots <= 0 {
		req.Slots = 1
	}
	if req.CtxPerSlot <= 0 {
		req.CtxPerSlot = 8192
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = defaultTuneTokens
	}
	if req.MinGainPct <= 0 {
		req.MinGainPct = defaultTuneMinGain
	}
	if req.PromptTokens > 0 && req.CtxPerSlot < req.PromptTokens+req.MaxTokens+512 {
		req.CtxPerSlot = ((req.PromptTokens + req.MaxTokens + 1023) / 1024) * 1024
	}

	modelPath := req.Path
	if modelPath == "" {
		if in, ok := s.resolveInstall(); ok && (req.Model == "" || in.model.ID == req.Model) {
			modelPath = in.modelPath
		}
	}
	if modelPath == "" {
		return TuneReport{}, errors.New("specify --path GGUF|.basalt (or install a model first)")
	}
	hw, err := s.Hardware(ctx, true)
	if err != nil {
		return TuneReport{}, err
	}
	var activeGPUs []probe.GPU
	var inheritedCVD string
	if len(req.Cards) > 0 {
		for _, cid := range req.Cards {
			for _, g := range hw.GPUs {
				if g.Index == cid {
					activeGPUs = append(activeGPUs, g)
					break
				}
			}
		}
		if len(activeGPUs) == 0 {
			return TuneReport{}, fmt.Errorf("requested cards %v not found in probed hardware", req.Cards)
		}
	} else if cvd := strings.TrimSpace(os.Getenv("CUDA_VISIBLE_DEVICES")); cvd != "" && cvd != "none" && cvd != "-1" {
		// Respect an active GPU lease (e.g. Hive card.Arbiter / hive collab -card) so tune never
		// expands onto unleased peer cards on multi-GPU hosts.
		inheritedCVD = cvd
		activeGPUs = selectGPUsFromCVD(ctx, hw.GPUs, cvd)
	}
	if len(activeGPUs) == 0 {
		for _, g := range hw.GPUs {
			if strings.EqualFold(g.Vendor, "nvidia") {
				activeGPUs = append(activeGPUs, g)
			}
		}
		if len(activeGPUs) == 0 && len(hw.GPUs) > 0 {
			activeGPUs = append(activeGPUs, hw.GPUs[0])
		}
	}

	choice := SelectBackend(BackendGateInput{
		Preference:  req.Backend,
		BinOverride: req.BackendBin,
		BackendsCfg: s.BackendsSettings(),
		DataDir:     s.dir,
		GPUs:        activeGPUs,
		ModelPath:   modelPath,
	})
	if choice.Kind != RunnerLlama {
		return s.tuneAltBackend(ctx, req, modelPath, hw, activeGPUs, choice)
	}

	bin := s.anyServer()
	if bin == "" && req.Runner == nil {
		return TuneReport{}, errors.New("no llama.cpp backend is installed")
	}

	topo := probe.AnalyzeTopology(activeGPUs)
	backendTag := s.backendNow()
	key := TuneKey{
		TopoFingerprint: topo.Fingerprint,
		BackendTag:      backendTag,
		ModelKey:        filepath.Base(modelPath),
	}

	var help *Help
	var known map[string]bool
	if bin != "" {
		help = helpOf(bin, s.cfg.ExtraEnv)
		if help != nil {
			known = help.Flags
		}
	}

	// Derive a safe shape for the target model on the selected GPU(s).
	kv := req.KVType
	if kv == "" {
		if len(activeGPUs) > 0 && PreferF16KVFor(activeGPUs[0], hasMTP(modelPath)) {
			kv = "f16"
		} else {
			kv = "q8_0"
		}
	}
	shape := fit.Shape{Slots: req.Slots, CtxPerSlot: req.CtxPerSlot, KVType: kv}
	var headroomMiB int
	var isMoE bool
	var expertMiBLayer float64
	if info, err := plan.ReadInfo(modelPath); err == nil {
		isMoE = info.NExpert > 0 && info.ExpertLayers > 0
		if seed, _, err := fit.Seed(info, kv); err == nil {
			expertMiBLayer = seed.ExpertMiBPerLayer
			totalVRAM := 0
			for _, g := range activeGPUs {
				totalVRAM += max(0, g.VRAMTotalMiB-g.VRAMUsedMiB)
			}
			rm := fit.Room{
				VRAMTotal: totalVRAM,
				RAMAvail:  hw.RAMAvailMiB,
				NoGPU:     len(activeGPUs) == 0,
				Unified:   len(activeGPUs) == 1 && activeGPUs[0].UnifiedMemory,
			}
			w := fit.Wants{
				Slots:    req.Slots,
				MinSlots: 1,
				CtxMax:   req.CtxPerSlot,
				CtxFloor: min(4096, req.CtxPerSlot),
				KVType:   kv,
				MoeCache: known != nil && known["--moe-cache-mib"],
			}
			if chosen, cerr := fit.Choose(seed, rm, w); cerr == nil {
				shape = chosen
				headroomMiB = max(0, totalVRAM-chosen.VRAMMiB)
			}
		}
	}

	baseArgs, _ := BuildArgs(modelPath, shape, "127.0.0.1", 0, "tune", known, nil)
	if len(activeGPUs) > 0 && plan.AccelOf(backendTag) == "cuda" {
		ub := RecommendedUBatchFor(activeGPUs[0], shape.CtxPerSlot, headroomMiB)
		baseArgs = withUBatch(baseArgs, ub, known)
	}
	if len(activeGPUs) > 1 {
		cs := fit.CardsShape{Shape: shape, Split: fit.SplitCards}
		share := 1.0 / float64(len(activeGPUs))
		for _, g := range activeGPUs {
			cs.Cards = append(cs.Cards, fit.CardShare{Card: g.Index, Share: share})
		}
		baseArgs = append(baseArgs, mindCardArgsForGPUs(cs, help, "", activeGPUs, isMoE)...)
	}
	if known != nil && known["--fit"] {
		baseArgs = append(baseArgs, "--fit", "off")
	}
	if al := AntiLagArgs(known, hw, shape); len(al) > 0 {
		baseArgs = mergeMindArgs(baseArgs, al, help)
	}
	if shape.MoeCacheMiB == 0 {
		if mc := moeCacheArgs(0, shape.NCpuMoe, effectiveSplitMode(baseArgs, help), headroomMiB, known); len(mc) > 0 {
			baseArgs = append(baseArgs, mc...)
		}
	}
	if len(activeGPUs) > 0 && shape.NCpuMoe > 0 && known != nil && known["--moe-cache-cpu-share"] && effectiveSplitMode(baseArgs, help) != "tensor" {
		if cacheMiB := activeIntFlag(baseArgs, "--moe-cache-mib", "--moe-cache-mib"); cacheMiB > 0 {
			if sh, ok := plan.RecommendedMoECacheCPUShare(hw, activeGPUs[0], cacheMiB, shape.NCpuMoe, expertMiBLayer); ok {
				shape.MoeCacheCPUShare = sh
				baseArgs = withMoECacheCPUShare(baseArgs, sh, help)
			}
		}
	}

	// Resolve optional drafter model (explicit req.DraftPath or paired catalog drafter on disk).
	draftPath := strings.TrimSpace(req.DraftPath)
	draftSpecType := strings.TrimSpace(req.SpecType)
	draftBlockSize := 0
	if draftPath == "" {
		if cat, cerr := s.catalog(); cerr == nil {
			var cm catalog.Model
			var ok bool
			if req.Model != "" {
				cm, ok = cat.Model(req.Model)
			}
			if !ok {
				cm, ok = cat.ModelByName(filepath.Base(modelPath))
			}
			if ok && cm.Drafter != nil {
				cand := filepath.Join(s.dir, "models", cm.Drafter.File)
				if _, err := os.Stat(cand); err == nil {
					draftPath = cand
					if draftSpecType == "" {
						draftSpecType = cm.Drafter.Type
					}
					if cm.Drafter.DefaultMax > 0 {
						draftBlockSize = cm.Drafter.DefaultMax
					}
				}
			}
		}
	}
	if draftPath != "" {
		if _, err := os.Stat(draftPath); err != nil {
			if req.Logf != nil {
				req.Logf("tune: skipping drafter %s: %v", draftPath, err)
			}
			draftPath = ""
		} else if _, meta, err := readDraftHeader(draftPath); err == nil {
			if draftSpecType == "" {
				draftSpecType = meta.DetectedSpecType
			}
			if draftBlockSize == 0 && meta.BlockSize > 0 {
				draftBlockSize = meta.BlockSize
			}
		}
	}

	baseEnv := append([]string{}, s.cfg.ExtraEnv...)
	if len(activeGPUs) > 0 && !activeGPUs[0].UnifiedMemory && plan.AccelOf(backendTag) == "cuda" {
		if inheritedCVD != "" {
			baseEnv = append(baseEnv, "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES="+inheritedCVD)
		} else {
			ids := make([]string, len(activeGPUs))
			for i, g := range activeGPUs {
				ids[i] = strconv.Itoa(g.Index)
			}
			baseEnv = append(baseEnv, "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES="+strings.Join(ids, ","))
		}
		if acc := GPUAccelForGPUs(activeGPUs, "cuda", baseEnv); len(acc.Env) > 0 {
			baseEnv = append(baseEnv, acc.Env...)
		}
	}

	cands := GenerateTuneCandidatesWith(baseArgs, baseEnv, activeGPUs, shape, help, headroomMiB, TuneCandidateOpts{
		Hardware:       hw,
		ExpertMiBLayer: expertMiBLayer,
		HasMTP:         hasMTP(modelPath),
		DraftPath:      draftPath,
		DraftSpecType:  draftSpecType,
		DraftBlockSize: draftBlockSize,
	})
	runner := req.Runner
	if runner == nil {
		runner = &LlamaTuneRunner{
			Bin:          bin,
			LogDir:       filepath.Join(s.dir, "logs"),
			LoadTimeout:  s.cfg.LoadTimeout,
			PromptTokens: req.PromptTokens,
			MaxTokens:    req.MaxTokens,
		}
	}
	rep, err := RunTuneTournament(ctx, key, cands, runner, req.MinGainPct, req.Logf)
	if err != nil {
		return TuneReport{}, err
	}
	rep.Entry.Runner = string(RunnerLlama)
	rep.Entry.KVType = shape.KVType
	rep.Entry.PromptTokens = req.PromptTokens
	if err := LoadTuneStore(s.dir).Record(rep.Entry); err != nil {
		return rep, fmt.Errorf("tune: failed saving tune.json: %w", err)
	}
	s.recordTuneBookPerf(modelPath, activeGPUs, backendTag, rep.Entry)
	return rep, nil
}

// tuneAltBackend runs an isolated calibration tournament for basalt (Blackwell sm_120+) or
// tempest (AMD RDNA 2-4), persists the winning KV/drafter/kv-resident knobs in tune.json, and
// records calibrated rates into state.json's calibration book.
func (s *Supervisor) tuneAltBackend(
	ctx context.Context,
	req TuneRequest,
	modelPath string,
	hw probe.Hardware,
	activeGPUs []probe.GPU,
	choice BackendChoice,
) (TuneReport, error) {
	topo := probe.AnalyzeTopology(activeGPUs)
	backendTag := string(choice.Kind)
	key := TuneKey{
		TopoFingerprint: topo.Fingerprint,
		BackendTag:      backendTag,
		ModelKey:        filepath.Base(modelPath),
	}
	altHelp := altHelpOf(choice.Bin, s.dir, choice.Kind, s.cfg.ExtraEnv)
	var vramMiB int
	if len(activeGPUs) > 0 {
		vramMiB = activeGPUs[0].VRAMTotalMiB
	}
	shape := fit.Shape{Slots: req.Slots, CtxPerSlot: req.CtxPerSlot, KVType: req.KVType}
	kvCacheDir := filepath.Join(s.dir, "kv-tier", "tune")
	_ = os.MkdirAll(kvCacheDir, 0o700)

	cands := GenerateAltTuneCandidates(
		choice.Kind,
		modelPath,
		"127.0.0.1",
		shape,
		max(1, len(activeGPUs)),
		vramMiB,
		s.KVTierSettings(),
		kvCacheDir,
		s.cfg.ExtraEnv,
		altHelp,
	)

	runner := req.Runner
	if runner == nil {
		var cudaUUIDs []string
		var amdIndices []int
		for _, g := range activeGPUs {
			if strings.EqualFold(g.Vendor, "amd") {
				amdIndices = append(amdIndices, g.Index)
			}
		}
		runner = &AltTuneRunner{
			Kind:         choice.Kind,
			Bin:          choice.Bin,
			DataDir:      s.dir,
			LogDir:       filepath.Join(s.dir, "logs"),
			CUDAUUIDs:    cudaUUIDs,
			AMDIndices:   amdIndices,
			LoadTimeout:  s.cfg.LoadTimeout,
			PromptTokens: req.PromptTokens,
			MaxTokens:    req.MaxTokens,
		}
	}

	rep, err := RunTuneTournament(ctx, key, cands, runner, req.MinGainPct, req.Logf)
	if err != nil {
		return TuneReport{}, err
	}
	rep.Entry.Runner = string(choice.Kind)
	rep.Entry.KVType = rep.Entry.AltKV
	rep.Entry.PromptTokens = req.PromptTokens
	if err := LoadTuneStore(s.dir).Record(rep.Entry); err != nil {
		return rep, fmt.Errorf("tune: failed saving tune.json: %w", err)
	}
	s.recordTuneBookPerf(modelPath, activeGPUs, backendTag, rep.Entry)
	return rep, nil
}

// recordTuneBookPerf persists tuned prefill/decode speeds into state.json's calibration book
// (s.st.Book) keyed by (model, GPU, backend) so status, routers, and mind wake views reflect
// empirically tuned performance immediately.
func (s *Supervisor) recordTuneBookPerf(modelPath string, activeGPUs []probe.GPU, backendTag string, entry TuneEntry) {
	if len(activeGPUs) == 0 || (entry.PrefillTokS <= 0 && entry.DecodeTokS <= 0) {
		return
	}
	gpuNames := make([]string, len(activeGPUs))
	for i, g := range activeGPUs {
		gpuNames[i] = g.Name
	}
	gpuLabel := strings.Join(gpuNames, " + ")
	modelID := filepath.Base(modelPath)
	if st, err := os.Stat(modelPath); err == nil {
		modelID = fmt.Sprintf("file:%s:%d:%d", modelPath, st.Size(), st.ModTime().UnixNano())
	}
	bookKey := fit.BookKey(modelID, gpuLabel, backendTag)
	curBackend := s.backendNow()
	mk := ""
	if backendTag == curBackend {
		mk = s.mindKey(modelPath, gpuLabel)
	}
	now := time.Now()
	s.mu.Lock()
	_, ok := s.st.Book.RecordPerf(bookKey, entry.PrefillTokS, entry.DecodeTokS, now)
	if mk != "" && mk != bookKey {
		_, ok2 := s.st.Book.RecordPerf(mk, entry.PrefillTokS, entry.DecodeTokS, now)
		ok = ok || ok2
	}
	s.mu.Unlock()
	if ok {
		s.save()
	}
}

// selectGPUsFromCVD resolves a CUDA_VISIBLE_DEVICES value (comma-separated integer indices or
// GPU-... UUIDs) against probed GPUs so an external GPU lease is strictly honored.
func selectGPUsFromCVD(ctx context.Context, gpus []probe.GPU, cvd string) []probe.GPU {
	tokens := strings.Split(cvd, ",")
	byIdx := map[int]probe.GPU{}
	for _, g := range gpus {
		if strings.EqualFold(g.Vendor, "nvidia") {
			byIdx[g.Index] = g
		}
	}
	var uuidToIdx map[string]int
	var out []probe.GPU
	seen := map[int]bool{}
	for _, tok := range tokens {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		if idx, err := strconv.Atoi(tok); err == nil {
			if g, ok := byIdx[idx]; ok && !seen[idx] {
				seen[idx] = true
				out = append(out, g)
			}
			continue
		}
		if uuidToIdx == nil {
			uuidToIdx = map[string]int{}
			if raw, err := (probe.OSSources{}).Run(ctx, "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"); err == nil {
				for _, line := range strings.Split(string(raw), "\n") {
					f := strings.Split(strings.TrimSpace(line), ",")
					if len(f) == 2 {
						if idx, err := strconv.Atoi(strings.TrimSpace(f[0])); err == nil {
							uuidToIdx[strings.TrimSpace(f[1])] = idx
						}
					}
				}
			}
		}
		if idx, ok := uuidToIdx[tok]; ok && !seen[idx] {
			if g, ok := byIdx[idx]; ok {
				seen[idx] = true
				out = append(out, g)
			}
		}
	}
	return out
}
