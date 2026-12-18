package run

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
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

func TestAutoSlotsDegradesMoE(t *testing.T) {
	cases := []struct {
		name string
		base fit.Shape
		cand fit.Shape
		want bool
	}{
		{
			name: "whole GPU MoE scaling without offload",
			base: fit.Shape{Slots: 1, NCpuMoe: 0, MoeCacheMiB: 0},
			cand: fit.Shape{Slots: 2, NCpuMoe: 0, MoeCacheMiB: 0},
			want: false,
		},
		{
			name: "whole GPU MoE spilling to static offload",
			base: fit.Shape{Slots: 1, NCpuMoe: 0, MoeCacheMiB: 0},
			cand: fit.Shape{Slots: 2, NCpuMoe: 3, MoeCacheMiB: 0},
			want: true,
		},
		{
			name: "whole GPU MoE spilling to cached offload",
			base: fit.Shape{Slots: 1, NCpuMoe: 0, MoeCacheMiB: 0},
			cand: fit.Shape{Slots: 2, NCpuMoe: 30, MoeCacheMiB: 5120},
			want: true,
		},
		{
			name: "cached MoE preserving cache and cpu_share",
			base: fit.Shape{Slots: 1, NCpuMoe: 40, MoeCacheMiB: 14592, MoeCacheCPUShare: 0},
			cand: fit.Shape{Slots: 2, NCpuMoe: 40, MoeCacheMiB: 14592, MoeCacheCPUShare: 0},
			want: false,
		},
		{
			name: "cached MoE shrinking cache",
			base: fit.Shape{Slots: 1, NCpuMoe: 41, MoeCacheMiB: 7424, MoeCacheCPUShare: 0},
			cand: fit.Shape{Slots: 2, NCpuMoe: 41, MoeCacheMiB: 5120, MoeCacheCPUShare: 0},
			want: true,
		},
		{
			name: "cached MoE collapsing to uncached static offload with lower ncmoe (sprinter qwen4 regression)",
			base: fit.Shape{Slots: 1, NCpuMoe: 41, MoeCacheMiB: 7424, MoeCacheCPUShare: 0},
			cand: fit.Shape{Slots: 4, NCpuMoe: 40, MoeCacheMiB: 0, MoeCacheCPUShare: 0},
			want: true,
		},
		{
			name: "cached MoE raising cpu_share",
			base: fit.Shape{Slots: 1, NCpuMoe: 41, MoeCacheMiB: 4096, MoeCacheCPUShare: 0.25},
			cand: fit.Shape{Slots: 2, NCpuMoe: 41, MoeCacheMiB: 4096, MoeCacheCPUShare: 0.50},
			want: true,
		},
		{
			name: "cached MoE improving to whole GPU",
			base: fit.Shape{Slots: 1, NCpuMoe: 41, MoeCacheMiB: 7424, MoeCacheCPUShare: 0},
			cand: fit.Shape{Slots: 2, NCpuMoe: 0, MoeCacheMiB: 0, MoeCacheCPUShare: 0},
			want: false,
		},
		{
			name: "static offload keeping same ncmoe",
			base: fit.Shape{Slots: 1, NCpuMoe: 10},
			cand: fit.Shape{Slots: 2, NCpuMoe: 10},
			want: false,
		},
		{
			name: "static offload improving to fewer cpu layers",
			base: fit.Shape{Slots: 1, NCpuMoe: 10},
			cand: fit.Shape{Slots: 2, NCpuMoe: 8},
			want: false,
		},
		{
			name: "static offload moving more experts to CPU",
			base: fit.Shape{Slots: 1, NCpuMoe: 10},
			cand: fit.Shape{Slots: 2, NCpuMoe: 12},
			want: true,
		},
		{
			name: "dense model staying on GPU",
			base: fit.Shape{Slots: 1},
			cand: fit.Shape{Slots: 4},
			want: false,
		},
		{
			name: "dense model spilling layers to CPU",
			base: fit.Shape{Slots: 1},
			cand: fit.Shape{Slots: 2, CPULayers: 4},
			want: true,
		},
		{
			name: "dense model falling back to CPUOnly",
			base: fit.Shape{Slots: 1},
			cand: fit.Shape{Slots: 2, CPUOnly: true},
			want: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := autoSlotsDegradesMoE(tc.base, tc.cand); got != tc.want {
				t.Fatalf("autoSlotsDegradesMoE(%+v, %+v) = %v, want %v", tc.base, tc.cand, got, tc.want)
			}
		})
	}
}

func newPickShapeTestSup(t *testing.T, vramTotalMiB, vramUsedMiB, ramAvailMiB int, moeCache bool, models []catalog.Model) *Supervisor {
	t.Helper()
	dir := t.TempDir()
	binDir := filepath.Join(dir, "backends", "fake")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(binDir, serverBinName())
	if err := os.WriteFile(bin, []byte(""), 0o755); err != nil {
		t.Fatal(err)
	}
	flags := map[string]bool{"-m": true, "-ngl": true, "-np": true, "-c": true, "--n-cpu-moe": true}
	if moeCache {
		flags["--moe-cache-mib"] = true
		flags["--moe-cache-cpu-share"] = true
	}
	helpCache.Store(bin, &Help{Flags: flags})
	t.Cleanup(func() { helpCache.Delete(bin) })

	cfg := Config{
		DataDir: dir,
		Catalog: &catalog.Catalog{Version: 10, Models: models},
		Probe: func(context.Context) (probe.Hardware, error) {
			return probe.Hardware{
				OS: "linux", Arch: "amd64", RAMTotalMiB: ramAvailMiB + 8192, RAMAvailMiB: ramAvailMiB, DiskFreeMiB: 500000,
				GPUs: []probe.GPU{{Index: 0, Name: "NVIDIA GeForce RTX 5080", Vendor: "nvidia", VRAMTotalMiB: vramTotalMiB, VRAMUsedMiB: vramUsedMiB}},
			}, nil
		},
		Sense: func(_ context.Context, _ []int, _ int) gpusense.Picture {
			return gpusense.Picture{
				Adapters: []gpusense.Adapter{{
					Index: 0, Name: "NVIDIA GeForce RTX 5080", Vendor: "nvidia", VendorID: 0x10de,
					UUID: "GPU-test-0", DedicatedMiB: vramTotalMiB, UsedMiB: vramUsedMiB, Source: "nvidia-smi",
				}},
			}
		},
	}
	s, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		s.stop()
		if s.log != nil {
			_ = s.log.Close()
		}
	})
	return s
}

func TestPickShapeAutoSlotsWholeGPUMoEStopsBeforeOffload(t *testing.T) {
	// MoE model (~10 GiB weights, ~1.5 GiB KV per 64k q8_0 slot) on a 16 GiB GPU (~14.5 GiB budget):
	// slots 1..2 fit whole on GPU (NCpuMoe==0), while slot 3 only fits by offloading experts.
	models := []catalog.Model{{
		ID:   "moe-whole",
		MoE:  true,
		Size: 10 << 30,
		Footprint: &catalog.Footprint{
			FixedMiB:             10200,
			MiBPer1kCtx:          map[string]float64{"q8_0": 24.0},
			ScratchMiB:           60,
			ExpertLayers:         30,
			ExpertMiBPerLayer:    240,
			ExpertRAMMiBPerLayer: 300,
			MoESchedMiB:          180,
		},
	}}
	s := newPickShapeTestSup(t, 16303, 1600, 64000, true, models)

	var ask MindAsk
	if err := json.Unmarshal([]byte(`{"name":"m","model":"moe-whole","cards":[0],"slots":"auto","ctx_per_slot":65536,"kv_type":"q8_0"}`), &ask); err != nil {
		t.Fatal(err)
	}

	// Sanity-check: raw Fit at slots=3 succeeds only by offloading experts.
	q3 := ask.FitAsk
	q3.Slots = 3
	ans3, err := s.Fit(context.Background(), q3)
	if err != nil {
		t.Fatal(err)
	}
	cf3 := fitOf(ans3)
	if cf3 == nil || cf3.Fits != "yes" || cf3.Shape == nil || cf3.Shape.NCpuMoe == 0 {
		t.Fatalf("expected raw Fit at slots=3 to offload experts, got %+v", cf3)
	}

	slots, ctxPicked, ans, err := s.pickShape(context.Background(), ask, 0)
	if err != nil {
		t.Fatal(err)
	}
	cf := fitOf(ans)
	if cf == nil || cf.Shape == nil {
		t.Fatalf("missing shape in %+v", ans)
	}
	if slots != 2 || ctxPicked != 65536 || cf.Shape.NCpuMoe != 0 || cf.Shape.MoeCacheMiB != 0 {
		t.Fatalf("whole-GPU MoE auto-slots must scale to 2x65536 with NCpuMoe=0, got slots=%d ctx=%d shape=%+v", slots, ctxPicked, cf.Shape.Shape)
	}
}

func TestPickShapeAutoSlotsCachedMoEProtectsCache(t *testing.T) {
	// Models sprinter's RTX 5080 (16303 MiB, ~13367 MiB budget) + Qwen4-35B-A3B HQ3_K_XL
	// (41 expert layers, ~195 MiB/layer experts, 196608 ctx, q8_0 KV, slots: "auto").
	// At 1 slot it fits with NCpuMoe=41 and ~7424 MiB MoE cache; at 2..4 slots raw Fit
	// still reports "yes" by shrinking or collapsing the cache to 0 (uncached static offload).
	models := []catalog.Model{{
		ID:   "qwen4-35b-a3b",
		MoE:  true,
		Size: 15 << 30,
		Footprint: &catalog.Footprint{
			FixedMiB:             15300,
			MiBPer1kCtx:          map[string]float64{"q8_0": 12.0},
			ScratchMiB:           60,
			ExpertLayers:         41,
			ExpertMiBPerLayer:    300,
			ExpertRAMMiBPerLayer: 360,
			MoESchedMiB:          180,
		},
	}}
	// Budget = 16303 - 2808 - 128 = 13367 MiB.
	// At 1x196608 with NCpuMoe=41: base ~ (15300 - 41*300) + 180 + 60 + 2304 = 5544 MiB -> ~7424 MiB cache!
	// At 4x196608: KV grows ~3x2304 = +6912 MiB -> cache drops to 0 and static offload (NCpuMoe=40) still fits!
	s := newPickShapeTestSup(t, 16303, 2808, 64000, true, models)

	var ask MindAsk
	if err := json.Unmarshal([]byte(`{"name":"qwen4","model":"qwen4-35b-a3b","cards":[0],"slots":"auto","ctx_per_slot":196608,"kv_type":"q8_0"}`), &ask); err != nil {
		t.Fatal(err)
	}

	// Verify baseline at 1 slot uses MoE cache, and raw Fit at 2 and 4 slots cannibalizes it.
	q1 := ask.FitAsk
	q1.Slots = 1
	ans1, err := s.Fit(context.Background(), q1)
	if err != nil {
		t.Fatal(err)
	}
	cf1 := fitOf(ans1)
	if cf1 == nil || cf1.Fits != "yes" || cf1.Shape == nil || cf1.Shape.NCpuMoe != 41 || cf1.Shape.MoeCacheMiB < 6912 {
		t.Fatalf("expected 1-slot cached baseline (ncmoe=41, cache>=6912), got %+v", cf1)
	}
	q4 := ask.FitAsk
	q4.Slots = 4
	ans4, err := s.Fit(context.Background(), q4)
	if err != nil {
		t.Fatal(err)
	}
	cf4 := fitOf(ans4)
	if cf4 == nil || cf4.Fits != "yes" || cf4.Shape == nil || cf4.Shape.MoeCacheMiB != 0 {
		t.Fatalf("expected raw Fit at 4 slots to collapse MoE cache to 0, got %+v", cf4)
	}

	slots, ctxPicked, ans, err := s.pickShape(context.Background(), ask, 0)
	if err != nil {
		t.Fatal(err)
	}
	cf := fitOf(ans)
	if cf == nil || cf.Shape == nil {
		t.Fatalf("missing shape in %+v", ans)
	}
	if slots != 1 || ctxPicked != 196608 {
		t.Fatalf("cached MoE auto-slots must stay at 1x196608, got %dx%d (shape=%+v)", slots, ctxPicked, cf.Shape.Shape)
	}
	if cf.Shape.NCpuMoe != cf1.Shape.NCpuMoe || cf.Shape.MoeCacheMiB != cf1.Shape.MoeCacheMiB {
		t.Fatalf("cached MoE shape degraded: got %+v, want %+v", cf.Shape.Shape, cf1.Shape.Shape)
	}
}

func TestPickShapeAutoSlotsCachedMoESurplusVRAMScales(t *testing.T) {
	// Cached MoE where cache is already capped at 92% max fill (alignDown(0.92 * 40*400, 256) = 14592 MiB)
	// and genuine surplus VRAM exists above base + maxCache + stageHeadroom:
	// auto-slots should scale up until the next slot would shrink the cache.
	models := []catalog.Model{{
		ID:   "moe-surplus",
		MoE:  true,
		Size: 18 << 30,
		Footprint: &catalog.Footprint{
			FixedMiB:             18000,
			MiBPer1kCtx:          map[string]float64{"q4_0": 2.0},
			ScratchMiB:           60,
			ExpertLayers:         40,
			ExpertMiBPerLayer:    400,
			ExpertRAMMiBPerLayer: 450,
			MoESchedMiB:          180,
		},
	}}
	// Budget = 18128 - 300 - 128 = 17700 MiB:
	// - Whole GPU needs > 18100 MiB (fails); static N=1 needs ~17900 (fails); static N=2 fits -> chooseMoeCache wins.
	// - maxCache = 14592 MiB; base + stageHeadroom at 1 slot ~ 2720 MiB -> avail ~ 14980 MiB (~388 MiB surplus!).
	// - Each extra 32k slot costs ~80 MiB, so multiple slots fit without shrinking cache below 14592 MiB,
	//   and scaling stops once the next slot would drop cache below 14592 MiB.
	s := newPickShapeTestSup(t, 18128, 300, 64000, true, models)

	var ask MindAsk
	if err := json.Unmarshal([]byte(`{"name":"m","model":"moe-surplus","cards":[0],"slots":"auto","ctx_per_slot":32768,"kv_type":"q4_0"}`), &ask); err != nil {
		t.Fatal(err)
	}
	q1 := ask.FitAsk
	q1.Slots = 1
	ans1, err := s.Fit(context.Background(), q1)
	if err != nil {
		t.Fatal(err)
	}
	cf1 := fitOf(ans1)
	if cf1 == nil || cf1.Fits != "yes" || cf1.Shape == nil || cf1.Shape.NCpuMoe != 40 || cf1.Shape.MoeCacheMiB != 14592 {
		t.Fatalf("expected 1-slot capped 92%% cache (14592 MiB), got %+v", cf1)
	}

	slots, ctxPicked, ans, err := s.pickShape(context.Background(), ask, 0)
	if err != nil {
		t.Fatal(err)
	}
	cf := fitOf(ans)
	if cf == nil || cf.Shape == nil {
		t.Fatalf("missing shape in %+v", ans)
	}
	if slots < 2 || slots >= ask.SlotsMax || ctxPicked != 32768 {
		t.Fatalf("expected surplus cached MoE to scale into 2..%d slots before cache shrinks, got %dx%d (shape=%+v)", ask.SlotsMax-1, slots, ctxPicked, cf.Shape.Shape)
	}
	if cf.Shape.NCpuMoe != cf1.Shape.NCpuMoe || cf.Shape.MoeCacheMiB != 14592 || cf.Shape.MoeCacheCPUShare != cf1.Shape.MoeCacheCPUShare {
		t.Fatalf("scaled cached MoE must keep full cache: got %+v, base %+v", cf.Shape.Shape, cf1.Shape.Shape)
	}
	// Confirm slots+1 would indeed shrink the cache.
	qNext := ask.FitAsk
	qNext.Slots = slots + 1
	ansNext, err := s.Fit(context.Background(), qNext)
	if err != nil {
		t.Fatal(err)
	}
	cfNext := fitOf(ansNext)
	if cfNext != nil && cfNext.Fits == "yes" && cfNext.Shape != nil && cfNext.Shape.MoeCacheMiB >= 14592 {
		t.Fatalf("stopped early at %d slots even though %d slots kept cache=%d", slots, slots+1, cfNext.Shape.MoeCacheMiB)
	}
}

func TestPickShapeAutoSlotsDenseUnchanged(t *testing.T) {
	models := []catalog.Model{{
		ID:   "dense-8b",
		MoE:  false,
		Size: 5 << 30,
		Footprint: &catalog.Footprint{
			FixedMiB:    5500,
			MiBPer1kCtx: map[string]float64{"q4_0": 32.0},
			ScratchMiB:  60,
		},
	}}
	// Budget = 16303 - 1000 - 128 = 15175 MiB.
	// Fixed+scratch = 5560 MiB -> ~9615 MiB free for KV.
	// At 65536 ctx, each slot ~ 2048+ MiB -> fits 4 slots, 5th fails.
	s := newPickShapeTestSup(t, 16303, 1000, 32000, true, models)

	var ask MindAsk
	if err := json.Unmarshal([]byte(`{"name":"d","model":"dense-8b","cards":[0],"slots":"auto","ctx_per_slot":65536,"kv_type":"q4_0"}`), &ask); err != nil {
		t.Fatal(err)
	}

	slots, ctxPicked, ans, err := s.pickShape(context.Background(), ask, 0)
	if err != nil {
		t.Fatal(err)
	}
	cf := fitOf(ans)
	if cf == nil || cf.Shape == nil {
		t.Fatalf("missing shape in %+v", ans)
	}
	if slots != 4 || ctxPicked != 65536 || cf.Shape.NCpuMoe != 0 || cf.Shape.MoeCacheMiB != 0 {
		t.Fatalf("expected dense model to scale to 4x65536, got %dx%d shape=%+v", slots, ctxPicked, cf.Shape.Shape)
	}
}
