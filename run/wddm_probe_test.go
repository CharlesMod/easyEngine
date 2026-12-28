package run

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
)

func TestProbeWDDMSlowStart(t *testing.T) {
	baseline := fit.PerfStats{PrefillTokPerS: 800, DecodeTokPerS: 60, Samples: 5}

	t.Run("healthy-passes-in-one-trial", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			json.NewEncoder(w).Encode(map[string]any{
				"timings": map[string]any{"prompt_per_second": 750.0, "predicted_per_second": 55.0},
			})
		}))
		defer srv.Close()

		res := ProbeWDDMSlowStart(context.Background(), srv.Client(), srv.URL, baseline)
		if res.Confirmed || res.Trials != 1 || calls.Load() != 1 {
			t.Fatalf("healthy server should finish in 1 trial: res=%+v calls=%d", res, calls.Load())
		}
	})

	t.Run("cold-first-trial-recovers-on-second", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := calls.Add(1)
			if n == 1 {
				json.NewEncoder(w).Encode(map[string]any{
					"timings": map[string]any{"prompt_per_second": 100.0, "predicted_per_second": 8.0},
				})
				return
			}
			json.NewEncoder(w).Encode(map[string]any{
				"timings": map[string]any{"prompt_per_second": 780.0, "predicted_per_second": 58.0},
			})
		}))
		defer srv.Close()

		res := ProbeWDDMSlowStart(context.Background(), srv.Client(), srv.URL, baseline)
		if res.Confirmed || res.Trials != 2 || calls.Load() != 2 {
			t.Fatalf("cold-graph recovery should not confirm slow start: res=%+v calls=%d", res, calls.Load())
		}
	})

	t.Run("two-consecutive-slow-trials-confirm-wddm-paging", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			// Both prefill (120 < 400) and decode (9 < 30) are < 50% of baseline.
			json.NewEncoder(w).Encode(map[string]any{
				"timings": map[string]any{"prompt_n": 120, "prompt_ms": 1000.0, "predicted_n": 12, "predicted_ms": 1333.3},
			})
		}))
		defer srv.Close()

		res := ProbeWDDMSlowStart(context.Background(), srv.Client(), srv.URL, baseline)
		if !res.Confirmed || res.Trials != 2 || calls.Load() != 2 {
			t.Fatalf("expected confirmed WDDM slow start after 2 trials: res=%+v calls=%d", res, calls.Load())
		}
	})

	t.Run("prefill-only-slow-does-not-false-positive", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			json.NewEncoder(w).Encode(map[string]any{
				"timings": map[string]any{"prompt_per_second": 200.0, "predicted_per_second": 55.0},
			})
		}))
		defer srv.Close()

		res := ProbeWDDMSlowStart(context.Background(), srv.Client(), srv.URL, baseline)
		if res.Confirmed {
			t.Fatalf("must require BOTH prefill and decode < 50%%, got %+v", res)
		}
	})

	t.Run("no-baseline-or-non-windows-skips", func(t *testing.T) {
		if shouldCheckWDDMSlowStart("linux", "cuda", fit.Shape{}, baseline) {
			t.Fatal("linux must skip WDDM probe")
		}
		if shouldCheckWDDMSlowStart("windows", "vulkan", fit.Shape{}, baseline) {
			t.Fatal("non-cuda must skip WDDM probe")
		}
		if shouldCheckWDDMSlowStart("windows", "cuda", fit.Shape{CPUOnly: true}, baseline) {
			t.Fatal("CPU-only must skip WDDM probe")
		}
		if shouldCheckWDDMSlowStart("windows", "cuda", fit.Shape{}, fit.PerfStats{}) {
			t.Fatal("missing baseline must skip WDDM probe")
		}
		if !shouldCheckWDDMSlowStart("windows", "cuda", fit.Shape{}, baseline) {
			t.Fatal("windows + cuda + full-GPU + baseline should run WDDM probe")
		}
	})

	t.Run("http-error-fails-open", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		}))
		defer srv.Close()

		if res := ProbeWDDMSlowStart(context.Background(), srv.Client(), srv.URL, baseline); res.Confirmed {
			t.Fatalf("HTTP error must fail open, got %+v", res)
		}
	})
}
