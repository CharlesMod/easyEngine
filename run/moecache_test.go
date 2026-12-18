package run

import (
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
)

func TestBuildArgsMoeCacheFlags(t *testing.T) {
	known := map[string]bool{
		"-m": true, "-ngl": true, "-np": true, "-c": true, "-ctk": true, "-ctv": true,
		"--n-cpu-moe": true, "--moe-cache-mib": true, "--moe-cache-cpu-share": true,
		"--no-kv-unified": true, "-fa": true, "-b": true, "-ub": true,
		"--jinja": true, "--reasoning": true, "--cache-reuse": true, "--metrics": true, "--slots": true,
		"--host": true, "--port": true, "-a": true,
	}
	s := fit.Shape{Slots: 3, CtxPerSlot: 16384, NCpuMoe: 30, MoeCacheMiB: 2304, MoeCacheCPUShare: 0.75, KVType: "q4_0"}
	args, dropped := BuildArgs("m.gguf", s, "127.0.0.1", 1234, "campfire", known, nil)
	line := " " + strings.Join(args, " ") + " "
	for _, want := range []string{" --n-cpu-moe 30 ", " --moe-cache-mib 2304 ", " --moe-cache-cpu-share 0.75 "} {
		if !strings.Contains(line, want) {
			t.Errorf("missing %q in %q", want, line)
		}
	}
	if len(dropped) != 0 {
		t.Errorf("unexpected dropped: %v", dropped)
	}

	// Older binary without --moe-cache-mib drops the cache flags rather than passing unknown args.
	delete(known, "--moe-cache-mib")
	delete(known, "--moe-cache-cpu-share")
	argsOld, droppedOld := BuildArgs("m.gguf", s, "127.0.0.1", 1234, "campfire", known, nil)
	lineOld := strings.Join(argsOld, " ")
	if strings.Contains(lineOld, "--moe-cache-") {
		t.Errorf("older binary should not receive --moe-cache-* flags: %q", lineOld)
	}
	if len(droppedOld) != 2 {
		t.Errorf("expected 2 dropped flags, got %v", droppedOld)
	}
}

func TestMergeMindArgsMoeCacheOverrides(t *testing.T) {
	base := []string{"-m", "x.gguf", "--n-cpu-moe", "30", "--moe-cache-mib", "4352", "--moe-cache-cpu-share", "0.50"}

	// Explicit --n-cpu-moe without --moe-cache-mib strips auto-planned cache flags.
	got1 := strings.Join(mergeMindArgs(base, []string{"--n-cpu-moe", "12"}, nil), " ")
	if strings.Contains(got1, "--moe-cache-") || !strings.Contains(got1, "--n-cpu-moe 12") {
		t.Fatalf("explicit --n-cpu-moe should drop auto cache flags: %q", got1)
	}

	// Explicit --moe-cache-mib 0 strips both cache flags cleanly.
	got2 := strings.Join(mergeMindArgs(base, []string{"--moe-cache-mib", "0"}, nil), " ")
	if strings.Contains(got2, "--moe-cache-cpu-share") || strings.Count(got2, "--moe-cache-mib") != 1 {
		t.Fatalf("explicit --moe-cache-mib 0 should drop cpu-share and replace cache size: %q", got2)
	}

	// Explicit --moe-cache-mib 2048 replaces engine cache size while keeping --n-cpu-moe.
	got3 := strings.Join(mergeMindArgs(base, []string{"--moe-cache-mib", "2048"}, nil), " ")
	if !strings.Contains(got3, "--n-cpu-moe 30") || !strings.Contains(got3, "--moe-cache-mib 2048") || strings.Contains(got3, "4352") {
		t.Fatalf("explicit --moe-cache-mib 2048 override failed: %q", got3)
	}
}

func TestMoEOffloadSeedWithCache(t *testing.T) {
	fp := fit.Footprint{
		MoE:               true,
		FixedMiB:          10000,
		WeightsMiB:        9600,
		ExpertLayers:      30,
		ExpertMiBPerLayer: 245,
		MoESchedMiB:       125,
	}
	a := MindAsk{Args: []string{"--n-cpu-moe", "30", "--moe-cache-mib", "4096"}}
	a.settle()
	if a.nCpuMoe != 30 || a.moeCacheMiB != 4096 {
		t.Fatalf("settle parsed nCpuMoe=%d moeCacheMiB=%d", a.nCpuMoe, a.moeCacheMiB)
	}
	adj := moeOffloadSeed(fp, a.FitAsk)
	// 10000 - 30*245 + 125 + 4096 = 6871
	if adj.FixedMiB != 6871 {
		t.Fatalf("adj.FixedMiB = %.1f, want 6871", adj.FixedMiB)
	}
}

func TestMindCardArgsNoTensorSplitWithMoeCache(t *testing.T) {
	helpWithTensor := ParseHelp(`
-m, --model FNAME                       model path
-c, --ctx-size N                        ctx size
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-sm, --split-mode {none,layer,row,tensor}  how to split the model
`)
	cs := fit.CardsShape{
		Shape: fit.Shape{Slots: 1, CtxPerSlot: 65536, NCpuMoe: 30, MoeCacheMiB: 4096, KVType: "q4_0"},
		Split: fit.SplitCards,
		Cards: []fit.CardShare{{Card: 0, Share: 0.500}, {Card: 1, Share: 0.500}},
	}
	got := strings.Join(mindCardArgs(cs, helpWithTensor), " ")
	if strings.Contains(got, "--split-mode tensor") || !strings.Contains(got, "--split-mode layer") {
		t.Fatalf("MoE cache shape must never select --split-mode tensor: got %q", got)
	}
}
