package run

import (
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
)

func TestBuildArgsPerfDefaults(t *testing.T) {
	known := map[string]bool{
		"-m": true, "-ngl": true, "-np": true, "-c": true, "-ctk": true, "-ctv": true,
		"--no-kv-unified": true, "-fa": true, "-b": true, "-ub": true, "--layered-prefill": true,
		"--jinja": true, "--reasoning": true, "--cache-reuse": true, "--metrics": true, "--slots": true,
		"--host": true, "--port": true, "-a": true,
	}
	args, dropped := BuildArgs("m.gguf", fit.Shape{Slots: 2, CtxPerSlot: 262144, KVType: "q8_0"}, "127.0.0.1", 1234, "bees", known, nil)
	line := " " + strings.Join(args, " ") + " "
	for _, want := range []string{" -b 4096 ", " -ub 512 ", " --layered-prefill "} {
		if !strings.Contains(line, want) {
			t.Errorf("missing %q in %q", want, line)
		}
	}
	if len(dropped) != 0 {
		t.Errorf("unexpected dropped flags: %v", dropped)
	}

	// Small context clamps -b.
	argsSmall, _ := BuildArgs("m.gguf", fit.Shape{Slots: 1, CtxPerSlot: 2048, KVType: "q4_0"}, "127.0.0.1", 1234, "bees", known, nil)
	if !strings.Contains(" "+strings.Join(argsSmall, " ")+" ", " -b 2048 ") {
		t.Errorf("expected -b 2048 for 2048 ctx, got %v", argsSmall)
	}

	// Older binary without --layered-prefill omits it silently (never breaks stock builds or spams dropped warnings).
	delete(known, "--layered-prefill")
	argsOld, droppedOld := BuildArgs("m.gguf", fit.Shape{Slots: 1, CtxPerSlot: 65536, KVType: "q4_0"}, "127.0.0.1", 1234, "bees", known, nil)
	if strings.Contains(strings.Join(argsOld, " "), "--layered-prefill") {
		t.Errorf("older build must not receive --layered-prefill: %v", argsOld)
	}
	if len(droppedOld) != 0 {
		t.Errorf("optional perf flag should not spam dropped warnings: %v", droppedOld)
	}
	// Unknown help (known == nil) must also not blindly emit --layered-prefill.
	argsNil, _ := BuildArgs("m.gguf", fit.Shape{Slots: 1, CtxPerSlot: 65536, KVType: "q4_0"}, "127.0.0.1", 1234, "bees", nil, nil)
	if strings.Contains(strings.Join(argsNil, " "), "--layered-prefill") {
		t.Errorf("unknown help must not blindly emit --layered-prefill: %v", argsNil)
	}
}

func TestMindCardArgsTensorSplit(t *testing.T) {
	helpWithTensor := ParseHelp(`
-m, --model FNAME                       model path
-c, --ctx-size N                        ctx size
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-sm, --split-mode {none,layer,row,tensor}  how to split the model
--layered-prefill, --no-layered-prefill layer-major MoE prefill
`)
	helpNoTensor := ParseHelp(`
-m, --model FNAME                       model path
-c, --ctx-size N                        ctx size
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-sm, --split-mode {none,layer,row}      how to split the model
`)

	balanced := fit.CardsShape{
		Shape: fit.Shape{Slots: 2, CtxPerSlot: 262144, KVType: "q8_0"},
		Split: fit.SplitCards,
		Cards: []fit.CardShare{{Card: 0, Share: 0.500}, {Card: 1, Share: 0.500}},
	}
	got := strings.Join(mindCardArgs(balanced, helpWithTensor), " ")
	if got != "--split-mode tensor --main-gpu 0" {
		t.Fatalf("balanced dual-GPU with tensor support: got %q", got)
	}

	gotOld := strings.Join(mindCardArgs(balanced, helpNoTensor), " ")
	if !strings.Contains(gotOld, "--split-mode layer") || !strings.Contains(gotOld, "--tensor-split") {
		t.Fatalf("old binary without tensor split must keep layer split: got %q", gotOld)
	}

	asymmetric := fit.CardsShape{
		Shape: fit.Shape{Slots: 1, CtxPerSlot: 65536, KVType: "q8_0"},
		Split: fit.SplitCards,
		Cards: []fit.CardShare{{Card: 0, Share: 0.750}, {Card: 1, Share: 0.250}},
	}
	gotAsym := strings.Join(mindCardArgs(asymmetric, helpWithTensor), " ")
	if !strings.Contains(gotAsym, "--split-mode layer") {
		t.Fatalf("asymmetric cards must keep layer split: got %q", gotAsym)
	}
}

func TestMergeMindArgsOverridesDefaultsCleanly(t *testing.T) {
	base := []string{"-m", "x.gguf", "-b", "4096", "-ub", "512", "--layered-prefill", "--split-mode", "layer", "--tensor-split", "0.500,0.500", "--main-gpu", "0"}
	extra := []string{"--split-mode", "tensor", "--no-layered-prefill", "--batch-size", "2048", "-ub", "256"}
	got := strings.Join(mergeMindArgs(base, extra, nil), " ")

	if strings.Count(got, "--split-mode") != 1 || !strings.Contains(got, "--split-mode tensor") {
		t.Fatalf("expected single --split-mode tensor, got %q", got)
	}
	if strings.Contains(got, "--tensor-split") {
		t.Fatalf("expected --tensor-split dropped when overriding to tensor, got %q", got)
	}
	if strings.Contains(got, " --layered-prefill") || !strings.Contains(got, "--no-layered-prefill") {
		t.Fatalf("expected --layered-prefill replaced by --no-layered-prefill, got %q", got)
	}
	if strings.Contains(got, "-b 4096") || !strings.Contains(got, "--batch-size 2048") {
		t.Fatalf("expected -b 4096 replaced by --batch-size 2048, got %q", got)
	}
	if strings.Contains(got, "-ub 512") || !strings.Contains(got, "-ub 256") {
		t.Fatalf("expected -ub 512 replaced by -ub 256, got %q", got)
	}
}

func TestMoEOffloadSeed(t *testing.T) {
	fp := fit.Footprint{
		MoE:               true,
		FixedMiB:          18000,
		WeightsMiB:        17600,
		ExpertLayers:      40,
		ExpertMiBPerLayer: 400,
		MoESchedMiB:       180,
	}
	a := MindAsk{Args: []string{"--n-cpu-moe", "12"}}
	a.settle()
	if a.nCpuMoe != 12 {
		t.Fatalf("settle parsed nCpuMoe = %d, want 12", a.nCpuMoe)
	}
	adj := moeOffloadSeed(fp, a.FitAsk)
	// 18000 - 12*400 + 180 = 13380
	if adj.FixedMiB != 13380 {
		t.Fatalf("adj.FixedMiB = %.1f, want 13380", adj.FixedMiB)
	}
	if adj.WeightsMiB != 12800 {
		t.Fatalf("adj.WeightsMiB = %.1f, want 12800", adj.WeightsMiB)
	}
}

func TestMindCardArgsForArchAndOverride(t *testing.T) {
	helpWithTensor := ParseHelp(`
-m, --model FNAME                       model path
-c, --ctx-size N                        ctx size
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-sm, --split-mode {none,layer,row,tensor}  how to split the model
`)
	balanced := fit.CardsShape{
		Shape: fit.Shape{Slots: 1, CtxPerSlot: 65536, KVType: "q8_0"},
		Split: fit.SplitCards,
		Cards: []fit.CardShare{{Card: 0, Share: 0.500}, {Card: 1, Share: 0.500}},
	}

	// sm_60 MoE auto -> layer split
	gotP100MoE := strings.Join(mindCardArgsFor(balanced, helpWithTensor, "auto", GPUFamilyPascalFP16, true), " ")
	if !strings.Contains(gotP100MoE, "--split-mode layer") {
		t.Fatalf("sm_60 MoE auto expected layer split, got %q", gotP100MoE)
	}
	// sm_60 dense auto -> tensor split
	gotP100Dense := strings.Join(mindCardArgsFor(balanced, helpWithTensor, "auto", GPUFamilyPascalFP16, false), " ")
	if gotP100Dense != "--split-mode tensor --main-gpu 0" {
		t.Fatalf("sm_60 dense auto expected tensor split, got %q", gotP100Dense)
	}
	// sm_60 MoE explicit tensor override -> tensor split
	gotOverride := strings.Join(mindCardArgsFor(balanced, helpWithTensor, "tensor", GPUFamilyPascalFP16, true), " ")
	if gotOverride != "--split-mode tensor --main-gpu 0" {
		t.Fatalf("explicit tensor override expected tensor split, got %q", gotOverride)
	}
	// sm_61 explicit layer override -> layer split
	gotLayer := strings.Join(mindCardArgsFor(balanced, helpWithTensor, "layer", GPUFamilyPascalDP4A, false), " ")
	if !strings.Contains(gotLayer, "--split-mode layer") {
		t.Fatalf("explicit layer override expected layer split, got %q", gotLayer)
	}
}

func TestWithUBatchAndMoECacheArgs(t *testing.T) {
	known := map[string]bool{"-b": true, "-ub": true, "--moe-cache-mib": true}
	base := []string{"-m", "x.gguf", "-b", "4096", "-ub", "512"}
	if got := strings.Join(withUBatch(base, 2048, known), " "); !strings.Contains(got, "-ub 2048") {
		t.Fatalf("withUBatch 2048: got %q", got)
	}
	// Clamp to -b when -b < ub.
	smallB := []string{"-m", "x.gguf", "-b", "1024", "-ub", "512"}
	if got := strings.Join(withUBatch(smallB, 2048, known), " "); !strings.Contains(got, "-ub 1024") {
		t.Fatalf("withUBatch clamped to -b 1024: got %q", got)
	}

	// Auto MoE cache budgeting: headroom 1768 -> avail 1000 (above 768 MiB reserve) -> 60% = 600 -> floor64 = 576.
	if got := strings.Join(moeCacheArgs(0, 5, "none", 1768, known), " "); got != "--moe-cache-mib 576" {
		t.Fatalf("auto moeCacheArgs: got %q, want %q", got, "--moe-cache-mib 576")
	}
	// Tight headroom (727 MiB, below 768+256 MiB threshold) stays off so cuBLAS/layered-prefill never OOMs.
	if got := moeCacheArgs(0, 5, "none", 727, known); len(got) != 0 {
		t.Fatalf("tight headroom moeCacheArgs must stay off: %v", got)
	}
	// Explicit size.
	if got := strings.Join(moeCacheArgs(1024, 5, "layer", 400, known), " "); got != "--moe-cache-mib 1024" {
		t.Fatalf("explicit moeCacheArgs: got %q", got)
	}
	// Disabled (-1), tensor split, nCpuMoe == 0, or unsupported flag must all emit nil.
	if got := moeCacheArgs(-1, 5, "none", 2000, known); len(got) != 0 {
		t.Fatalf("disabled moeCacheArgs must be empty: %v", got)
	}
	if got := moeCacheArgs(0, 5, "tensor", 2000, known); len(got) != 0 {
		t.Fatalf("tensor split moeCacheArgs must be empty: %v", got)
	}
	if got := moeCacheArgs(0, 0, "none", 2000, known); len(got) != 0 {
		t.Fatalf("zero nCpuMoe moeCacheArgs must be empty: %v", got)
	}
	if got := moeCacheArgs(0, 5, "none", 2000, map[string]bool{"-ub": true}); len(got) != 0 {
		t.Fatalf("unsupported --moe-cache-mib must be empty: %v", got)
	}

	// mergeMindArgs strips --moe-cache-mib when extra overrides to --split-mode tensor.
	merged := strings.Join(mergeMindArgs([]string{"--split-mode", "layer", "--moe-cache-mib", "512"}, []string{"--split-mode", "tensor"}, nil), " ")
	if strings.Contains(merged, "--moe-cache-mib") {
		t.Fatalf("mergeMindArgs should strip --moe-cache-mib on tensor override: %q", merged)
	}
}

func TestAntiLagAndRecommendedThreads(t *testing.T) {
	known := map[string]bool{
		"--poll": true, "--prio": true, "-t": true, "--threads": true, "-tb": true, "--threads-batch": true,
	}

	// Dual-CCD Ryzen 9 9950X: 16 physical cores, two 8-core L3 CCDs.
	ryzen := probe.Hardware{Cores: 32, PhysicalCores: 16, L3Cores: 8}
	// Full-GPU: capped at 8 threads, --poll 0 --prio 0.
	gotFull := strings.Join(AntiLagArgs(known, ryzen, fit.Shape{Slots: 1, CtxPerSlot: 8192}), " ")
	if gotFull != "--poll 0 --prio 0 -t 8 -tb 8" {
		t.Fatalf("full-GPU dual-CCD anti-lag args = %q", gotFull)
	}
	// MoE partial CPU offload: decode -t pinned to one L3 CCD (8), batch -tb spans physical cores (16).
	gotOffload := strings.Join(AntiLagArgs(known, ryzen, fit.Shape{Slots: 1, CtxPerSlot: 8192, NCpuMoe: 10}), " ")
	if gotOffload != "--poll 0 --prio 0 -t 8 -tb 16" {
		t.Fatalf("MoE offload dual-CCD anti-lag args = %q", gotOffload)
	}

	// Intel hybrid 16 physical cores (8P+8E): capped at 8 for both -t and -tb to avoid E-core barrier stalls.
	hybrid := probe.Hardware{Cores: 24, PhysicalCores: 16, HybridCPU: true}
	gotHyb := strings.Join(AntiLagArgs(known, hybrid, fit.Shape{Slots: 1, CtxPerSlot: 8192, NCpuMoe: 6}), " ")
	if gotHyb != "--poll 0 --prio 0 -t 8 -tb 8" {
		t.Fatalf("hybrid offload anti-lag args = %q", gotHyb)
	}

	// Explicit mind/client override replaces anti-lag defaults cleanly without duplicates.
	overridden := strings.Join(mergeMindArgs(
		append([]string{"-m", "x.gguf"}, AntiLagArgs(known, ryzen, fit.Shape{})...),
		[]string{"--poll", "50", "--threads", "12"},
		nil,
	), " ")
	if strings.Contains(overridden, "--poll 0") || !strings.Contains(overridden, "--poll 50") {
		t.Fatalf("explicit --poll override failed: %q", overridden)
	}
	if strings.Contains(overridden, "-t 8") || !strings.Contains(overridden, "--threads 12") {
		t.Fatalf("explicit --threads override failed: %q", overridden)
	}

	// Unknown help (known == nil) omits all anti-lag args safely.
	if got := AntiLagArgs(nil, ryzen, fit.Shape{}); len(got) != 0 {
		t.Fatalf("nil known must emit nothing: %v", got)
	}
}
