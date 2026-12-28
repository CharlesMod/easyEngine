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

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/lifecycle"
	"github.com/CharlesMod/easyEngine/plan"
	"github.com/CharlesMod/easyEngine/probe"
)

const (
	tuneSeedPass1      = 42
	tuneSeedPass2      = 73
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
	Name           string   `json:"name"`
	Args           []string `json:"args,omitempty"`
	Env            []string `json:"env,omitempty"`
	SplitMode      string   `json:"split_mode,omitempty"`
	UBatch         int      `json:"ubatch,omitempty"`
	MoECacheMiB    int      `json:"moe_cache_mib,omitempty"`
	LayeredPrefill *bool    `json:"layered_prefill,omitempty"`
	ExtraEnv       []string `json:"extra_env,omitempty"` // candidate-specific env delta saved into TuneEntry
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

// PairedSamples reports whether trial matches ref with identical 64-hex SHA-256 output digests
// on every synthetic probe and finite positive timings.
func PairedSamples(ref, trial []TuneSample) bool {
	if len(ref) != len(TuneProbes) || len(trial) != len(ref) {
		return false
	}
	for i := range ref {
		a, b := ref[i], trial[i]
		if len(a.Digest) != 64 || a.Digest != b.Digest {
			return false
		}
		if math.IsNaN(a.DecodeMs) || math.IsInf(a.DecodeMs, 0) || a.DecodeMs <= 0 || a.DecodeMs >= 1e7 {
			return false
		}
		if math.IsNaN(b.DecodeMs) || math.IsInf(b.DecodeMs, 0) || b.DecodeMs <= 0 || b.DecodeMs >= 1e7 {
			return false
		}
		if math.IsNaN(a.PrefillMs) || math.IsInf(a.PrefillMs, 0) || a.PrefillMs < 0 || a.PrefillMs >= 1e7 {
			return false
		}
		if math.IsNaN(b.PrefillMs) || math.IsInf(b.PrefillMs, 0) || b.PrefillMs < 0 || b.PrefillMs >= 1e7 {
			return false
		}
	}
	return true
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

// ChooseTuneWinner applies the strict A/B-B/A acceptance gate across two seeds:
//  1. Exact SHA-256 digest parity on every probe in both seeds.
//  2. Challenger beats stock on pooled decode ms in BOTH seeds (max ratio < 1.0).
//  3. Mean pooled decode speedup >= minGainPct (default 2.0%, i.e. mean ratio <= 0.98).
//  4. Joint prefill + decode wall time does not increase on EITHER seed.
//  5. No single probe regresses across the pooled seeds (max per-task ratio <= 1.0, median < 1.0).
func ChooseTuneWinner(pass1, pass2 map[string][]TuneSample, names []string, minGainPct float64) (winner string, speedupPct float64, reason string) {
	if minGainPct <= 0 {
		minGainPct = defaultTuneMinGain
	}
	maxMeanRatio := 1.0 - minGainPct/100.0
	stock1, ok1 := pass1["stock"]
	stock2, ok2 := pass2["stock"]
	if !ok1 || !ok2 {
		return "stock", 0, "no challenger beat stock in pass 1"
	}

	bestName := "stock"
	bestRatio := 1.0
	lastReject := "no challenger met acceptance gate"

	for _, name := range names {
		if name == "stock" {
			continue
		}
		cand1, okA := pass1[name]
		cand2, okB := pass2[name]
		if !okA || !okB {
			continue
		}
		if !PairedSamples(stock1, cand1) || !PairedSamples(stock2, cand2) {
			lastReject = fmt.Sprintf("%s failed SHA-256 output parity", name)
			continue
		}
		r1 := sumDecodeMs(cand1) / sumDecodeMs(stock1)
		r2 := sumDecodeMs(cand2) / sumDecodeMs(stock2)
		meanRatio := (r1 + r2) / 2.0
		if math.Max(r1, r2) >= 1.0 {
			lastReject = fmt.Sprintf("%s did not win on both seeds (ratios %.4f, %.4f)", name, r1, r2)
			continue
		}
		if meanRatio > maxMeanRatio {
			lastReject = fmt.Sprintf("%s speedup %.2f%% below %.1f%% threshold", name, (1.0-meanRatio)*100.0, minGainPct)
			continue
		}
		// Joint prefill + decode wall-time gate: faster decode must never hide a slower prefill.
		if sumWallMs(cand1) > sumWallMs(stock1) || sumWallMs(cand2) > sumWallMs(stock2) {
			lastReject = fmt.Sprintf("%s regressed joint prefill+decode wall time", name)
			continue
		}
		perTask := make([]float64, len(TuneProbes))
		maxTask := 0.0
		for i := range TuneProbes {
			tr := (cand1[i].DecodeMs + cand2[i].DecodeMs) / (stock1[i].DecodeMs + stock2[i].DecodeMs)
			perTask[i] = tr
			if tr > maxTask {
				maxTask = tr
			}
		}
		sort.Float64s(perTask)
		median := perTask[len(perTask)/2]
		if len(perTask)%2 == 0 {
			median = (perTask[len(perTask)/2-1] + perTask[len(perTask)/2]) / 2.0
		}
		if maxTask > 1.0 || median >= 1.0 {
			lastReject = fmt.Sprintf("%s regressed an individual workload (max task ratio %.4f)", name, maxTask)
			continue
		}
		if meanRatio < bestRatio {
			bestRatio = meanRatio
			bestName = name
		}
	}
	if bestName == "stock" {
		return "stock", 0, lastReject
	}
	gain := math.Round((1.0-bestRatio)*10000) / 100
	return bestName, gain, fmt.Sprintf("%s won both seeds with exact parity (+%.2f%% decode, non-regressing wall time)", bestName, gain)
}

// RunTuneTournament executes the two-seed A/B -> B/A order-reversed tournament over candidates.
// Pass 1 (seed 42) runs "stock" first followed by each challenger. If any parity-matching
// challenger beats stock on Pass 1, Pass 2 (seed 73) runs the fastest qualifying challenger
// FIRST and "stock" SECOND to cancel thermal/boost drift.
func RunTuneTournament(ctx context.Context, key TuneKey, candidates []TuneCandidate, runner TuneRunner, minGainPct float64, logf func(string, ...any)) (TuneReport, error) {
	if len(candidates) == 0 || candidates[0].Name != "stock" {
		return TuneReport{}, errors.New("tune: candidates must begin with stock baseline")
	}
	if logf == nil {
		logf = func(string, ...any) {}
	}
	candByName := map[string]TuneCandidate{}
	names := make([]string, 0, len(candidates))
	for _, c := range candidates {
		candByName[c.Name] = c
		names = append(names, c.Name)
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
			logf("tune pass 1: %s failed: %v", c.Name, err)
			continue
		}
		pass1[c.Name] = rows
	}

	stock1 := pass1["stock"]
	stock1Ms := sumDecodeMs(stock1)
	topChallenger := ""
	topMs := stock1Ms
	for _, c := range candidates[1:] {
		rows, ok := pass1[c.Name]
		if !ok {
			continue
		}
		if !PairedSamples(stock1, rows) {
			logf("tune pass 1: %s rejected (output digest mismatch)", c.Name)
			continue
		}
		if ms := sumDecodeMs(rows); ms < topMs {
			topMs = ms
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

	winner, speedupPct, reason := ChooseTuneWinner(pass1, pass2, names, minGainPct)
	basePre, baseDec := pooledRates(pass1["stock"], pass2["stock"])
	winPre, winDec := pooledRates(pass1[winner], pass2[winner])
	winCand := candByName[winner]

	entry := TuneEntry{
		Key:            key,
		Winner:         winner,
		SplitMode:      winCand.SplitMode,
		UBatch:         winCand.UBatch,
		MoECacheMiB:    winCand.MoECacheMiB,
		LayeredPrefill: winCand.LayeredPrefill,
		Env:            append([]string(nil), winCand.ExtraEnv...),
		PrefillTokS:    winPre,
		DecodeTokS:     winDec,
		BaselineTokS:   baseDec,
		SpeedupPct:     speedupPct,
		ProbeDigest:    combinedDigest(pass1[winner]),
		TunedAt:        time.Now().UTC(),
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
			parity = PairedSamples(stock1, p1)
			if len(p2) > 0 && len(pass2["stock"]) > 0 {
				parity = parity && PairedSamples(pass2["stock"], p2)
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
// and NVLink-only P2P toggle).
func GenerateTuneCandidates(baseArgs, baseEnv []string, gpus []probe.GPU, shape fit.Shape, h *Help, headroomMiB int) []TuneCandidate {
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
	stockSplit := effectiveSplitMode(baseArgs, h)
	stockMoECache := activeIntFlag(baseArgs, "--moe-cache-mib", "--moe-cache-mib")
	stockLayered := hasExactFlag(baseArgs, "--layered-prefill")

	stock := TuneCandidate{
		Name:        "stock",
		Args:        append([]string(nil), baseArgs...),
		Env:         append([]string(nil), baseEnv...),
		SplitMode:   stockSplit,
		UBatch:      stockUB,
		MoECacheMiB: stockMoECache,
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
				Name:           fmt.Sprintf("ubatch-%d", ub),
				Args:           cArgs,
				Env:            append([]string(nil), baseEnv...),
				SplitMode:      stockSplit,
				UBatch:         ub,
				MoECacheMiB:    stockMoECache,
				LayeredPrefill: stock.LayeredPrefill,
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
				Args:           cArgs,
				Env:            append([]string(nil), baseEnv...),
				SplitMode:      altSplit,
				UBatch:         stockUB,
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
			Name:           name,
			Args:           cArgs,
			Env:            append([]string(nil), baseEnv...),
			SplitMode:      stockSplit,
			UBatch:         stockUB,
			MoECacheMiB:    stockMoECache,
			LayeredPrefill: &lp,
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
				Name:           name,
				Args:           cArgs,
				Env:            append([]string(nil), baseEnv...),
				SplitMode:      stockSplit,
				UBatch:         stockUB,
				MoECacheMiB:    mcVal,
				LayeredPrefill: stock.LayeredPrefill,
			})
		}
	}

	// 5. NVLink P2P challenger ONLY when bidirectional NVLink is confirmed across all GPUs.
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
			Args:           append([]string(nil), baseArgs...),
			Env:            withEnvOverride(baseEnv, "GGML_CUDA_P2P", altVal),
			SplitMode:      stockSplit,
			UBatch:         stockUB,
			MoECacheMiB:    stockMoECache,
			LayeredPrefill: stock.LayeredPrefill,
			ExtraEnv:       envDelta,
		})
	}

	return out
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
// waits event-driven for readiness (stdout listening line + /health), runs warmup + TuneProbes,
// and tears the process down cleanly.
type LlamaTuneRunner struct {
	Bin         string
	LogDir      string
	LoadTimeout time.Duration
	ReqTimeout  time.Duration
	MaxTokens   int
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
	samples := make([]TuneSample, 0, len(TuneProbes))
	for i, prompt := range TuneProbes {
		s, err := probeChatOnce(ctx, httpClient, baseURL, prompt, maxTokens, seed)
		if err != nil {
			return nil, fmt.Errorf("probe %d failed: %w", i, err)
		}
		s.Task = i
		samples = append(samples, s)
	}
	return samples, nil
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
	Model      string
	Path       string
	Cards      []int
	Slots      int
	CtxPerSlot int
	KVType     string
	MaxTokens  int
	MinGainPct float64
	Logf       func(string, ...any)
	Runner     TuneRunner // optional override for tests
}

// Tune runs an isolated A/B-B/A parity-gated calibration for req and persists the winner
// into <DataDir>/tune.json.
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
	bin := s.anyServer()
	if bin == "" && req.Runner == nil {
		return TuneReport{}, errors.New("no llama.cpp backend is installed")
	}
	modelPath := req.Path
	if modelPath == "" {
		if in, ok := s.resolveInstall(); ok && (req.Model == "" || in.model.ID == req.Model) {
			modelPath = in.modelPath
		}
	}
	if modelPath == "" {
		return TuneReport{}, errors.New("specify --path GGUF (or install a model first)")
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
	if info, err := plan.ReadInfo(modelPath); err == nil {
		isMoE = info.NExpert > 0 && info.ExpertLayers > 0
		if seed, _, err := fit.Seed(info, kv); err == nil {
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
		for i, g := range activeGPUs {
			cs.Cards = append(cs.Cards, fit.CardShare{Card: g.Index, Share: share})
			_ = i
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

	cands := GenerateTuneCandidates(baseArgs, baseEnv, activeGPUs, shape, help, headroomMiB)
	runner := req.Runner
	if runner == nil {
		runner = &LlamaTuneRunner{
			Bin:         bin,
			LogDir:      filepath.Join(s.dir, "logs"),
			LoadTimeout: s.cfg.LoadTimeout,
			MaxTokens:   req.MaxTokens,
		}
	}
	rep, err := RunTuneTournament(ctx, key, cands, runner, req.MinGainPct, req.Logf)
	if err != nil {
		return TuneReport{}, err
	}
	rep.Entry.KVType = shape.KVType
	if err := LoadTuneStore(s.dir).Record(rep.Entry); err != nil {
		return rep, fmt.Errorf("tune: failed saving tune.json: %w", err)
	}
	return rep, nil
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
