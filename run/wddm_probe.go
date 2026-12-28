package run

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"runtime"
	"strings"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
)

// wddmSlowRatio is the fraction of recorded baseline speed below which BOTH prefill and decode
// must fall across two consecutive probes to confirm Windows WDDM silent shared-VRAM paging.
const wddmSlowRatio = 0.50

// wddmProbePrompt is ~128 tokens so prefill speed is cleanly measurable without delaying startup.
var wddmProbePrompt = strings.Repeat("A short test. ", 32)

// SlowStartResult summarizes a Windows WDDM startup regression check.
type SlowStartResult struct {
	Confirmed   bool
	PrefillTokS float64
	DecodeTokS  float64
	Trials      int
}

// ProbeWDDMSlowStart runs a 2-trial /completion check against baseURL and compares both prefill
// and decode speeds against baseline (the calibration book's previously measured PerfStats for
// this model, GPU, and build). A single slow trial is re-checked once to rule out cold-graph
// capture; only two consecutive trials below 50% of baseline on BOTH prefill AND decode confirm
// silent WDDM shared-RAM paging. Errors or missing timings fail open (never reject a healthy start).
func ProbeWDDMSlowStart(ctx context.Context, client *http.Client, baseURL string, baseline fit.PerfStats) SlowStartResult {
	if baseline.Samples <= 0 || baseline.PrefillTokPerS <= 0 || baseline.DecodeTokPerS <= 0 {
		return SlowStartResult{}
	}
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	prefillFloor := baseline.PrefillTokPerS * wddmSlowRatio
	decodeFloor := baseline.DecodeTokPerS * wddmSlowRatio

	var res SlowStartResult
	for trial := 1; trial <= 2; trial++ {
		pf, tg, ok := runWDDMCompletionProbe(ctx, client, baseURL)
		if !ok {
			return SlowStartResult{Trials: trial}
		}
		res.Trials = trial
		res.PrefillTokS = pf
		res.DecodeTokS = tg
		if pf >= prefillFloor || tg >= decodeFloor {
			// Healthy (or recovered on trial 2 after cold graph capture).
			res.Confirmed = false
			return res
		}
	}
	res.Confirmed = true
	return res
}

func runWDDMCompletionProbe(ctx context.Context, client *http.Client, baseURL string) (prefillTokS, decodeTokS float64, ok bool) {
	body, _ := json.Marshal(map[string]any{
		"prompt":       wddmProbePrompt,
		"n_predict":    12,
		"temperature":  0,
		"seed":         42,
		"ignore_eos":   true,
		"stream":       false,
		"cache_prompt": false,
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/completion", bytes.NewReader(body))
	if err != nil {
		return 0, 0, false
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return 0, 0, false
	}
	raw, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil || resp.StatusCode != http.StatusOK {
		return 0, 0, false
	}
	var parsed struct {
		Timings struct {
			PromptPerSecond    float64 `json:"prompt_per_second"`
			PredictedPerSecond float64 `json:"predicted_per_second"`
			PromptN            int     `json:"prompt_n"`
			PromptMs           float64 `json:"prompt_ms"`
			PredictedN         int     `json:"predicted_n"`
			PredictedMs        float64 `json:"predicted_ms"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return 0, 0, false
	}
	pf := parsed.Timings.PromptPerSecond
	if pf <= 0 && parsed.Timings.PromptN > 0 && parsed.Timings.PromptMs > 0 {
		pf = float64(parsed.Timings.PromptN) / (parsed.Timings.PromptMs / 1000.0)
	}
	tg := parsed.Timings.PredictedPerSecond
	if tg <= 0 && parsed.Timings.PredictedN > 0 && parsed.Timings.PredictedMs > 0 {
		tg = float64(parsed.Timings.PredictedN) / (parsed.Timings.PredictedMs / 1000.0)
	}
	if pf <= 0 || tg <= 0 {
		return 0, 0, false
	}
	return pf, tg, true
}

// shouldCheckWDDMSlowStart reports whether a freshly loaded server should run the Windows WDDM
// slow-start regression probe: Windows + CUDA + GPU-resident shape + recorded speed baseline.
func shouldCheckWDDMSlowStart(goos, accel string, shape fit.Shape, baseline fit.PerfStats) bool {
	if goos == "" {
		goos = runtime.GOOS
	}
	if goos != "windows" || accel != "cuda" {
		return false
	}
	if shape.CPUOnly || shape.CPULayers > 0 {
		return false
	}
	return baseline.Samples > 0 && baseline.PrefillTokPerS > 0 && baseline.DecodeTokPerS > 0
}
