package fit_test

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
)

func TestBookRecordPerfAndWakeRoundTrip(t *testing.T) {
	b := &fit.Book{}
	key := fit.BookKey("file:/models/qwen.gguf:1024", "RTX 5080", "mind:cuda")
	now := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)

	if p := b.PerfOf(key); p.Samples != 0 || p.WakeSamples != 0 {
		t.Fatalf("expected empty PerfOf before recording, got %+v", p)
	}

	p, ok := b.RecordWake(key, 12.4, now)
	if !ok || p.WakeSeconds != 12.4 || p.WakeSamples != 1 {
		t.Fatalf("RecordWake #1: ok=%v perf=%+v", ok, p)
	}
	p, ok = b.RecordWake(key, 8.4, now.Add(time.Minute))
	if !ok || p.WakeSamples != 2 || p.WakeSeconds <= 8.4 || p.WakeSeconds >= 12.4 {
		t.Fatalf("RecordWake #2 EWMA: ok=%v perf=%+v", ok, p)
	}

	p, ok = b.RecordPerf(key, 1500, 62.5, now)
	if !ok || p.PrefillTokPerS != 1500 || p.DecodeTokPerS != 62.5 || p.Samples != 1 {
		t.Fatalf("RecordPerf #1: ok=%v perf=%+v", ok, p)
	}
	// Short prompt (prefill=0) updates only decode speed.
	p, ok = b.RecordPerf(key, 0, 50.5, now.Add(time.Second))
	if !ok || p.PrefillTokPerS != 1500 || p.DecodeTokPerS != 59.5 || p.Samples != 2 {
		t.Fatalf("RecordPerf #2 decode-only: ok=%v perf=%+v", ok, p)
	}

	// JSON round-trip preserves PerfStats alongside existing Calib fields.
	raw, err := json.Marshal(b)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var b2 fit.Book
	if err := json.Unmarshal(raw, &b2); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	got := b2.PerfOf(key)
	if got != p {
		t.Fatalf("round-trip mismatch: got %+v, want %+v", got, p)
	}
}
