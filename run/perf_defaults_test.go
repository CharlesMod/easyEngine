package run

import (
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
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
