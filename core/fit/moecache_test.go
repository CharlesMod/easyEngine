package fit

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

func campfireFootprint() Footprint {
	return Footprint{
		FixedMiB:          9961,
		PerTokenMiB:       9.973 / 1024,
		StatePerSlotMiB:   65.6,
		ScratchMiB:        60,
		MoE:               true,
		ExpertLayers:      30,
		ExpertMiBPerLayer: 245.5,
		ExpertRAMPerLayer: 301.9,
		MoESchedMiB:       125,
		HostBaseMiB:       1536,
		WeightsMiB:        9600,
		KVType:            "q4_0",
		TPS: &TPSCurve{Points: []TPSPoint{
			{NCpuMoe: 0, TPS: 105.4},
			{NCpuMoe: 3, TPS: 70.5},
			{NCpuMoe: 6, TPS: 54.4},
			{NCpuMoe: 12, TPS: 36.2},
			{NCpuMoe: 20, TPS: 25.4},
			{NCpuMoe: 30, TPS: 15.0},
		}},
	}
}

func TestMoeCacheChooseTiers(t *testing.T) {
	fp := campfireFootprint()
	game := Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20, MoeCache: true}

	// 16 GB card: fits whole on GPU — must NOT enable MoE cache or offload experts.
	r16 := Room{VRAMTotal: 16303, Others: 800, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 1.0}
	s16, err := Choose(fp, r16, game)
	if err != nil {
		t.Fatalf("16GB choose: %v", err)
	}
	if s16.NCpuMoe != 0 || s16.MoeCacheMiB != 0 || s16.CtxPerSlot != 65536 {
		t.Fatalf("16GB should stay whole on GPU, got %+v", s16)
	}

	// 12 GB card (budget ~9488 MiB, 24 GB RAM): full 3x65536 with dynamic MoE cache, beating static.
	r12 := Room{VRAMTotal: 12288, Others: 800, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 0.5}
	s12Static, err := Choose(fp, r12, Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20})
	if err != nil {
		t.Fatalf("12GB static choose: %v", err)
	}
	s12, err := Choose(fp, r12, game)
	if err != nil {
		t.Fatalf("12GB cached choose: %v", err)
	}
	b12, _, _ := r12.Budget()
	if s12.Slots != 3 || s12.CtxPerSlot != 65536 || s12.NCpuMoe != 30 || s12.MoeCacheMiB < 4096 {
		t.Fatalf("12GB cached unexpected shape: %+v", s12)
	}
	if s12.MoeCacheCPUShare != 0 {
		t.Fatalf("12GB cached (~60%% fill) expected cpu_share 0, got %.2f", s12.MoeCacheCPUShare)
	}
	if float64(s12.VRAMMiB) > b12+1 {
		t.Fatalf("12GB cached vram %d exceeds budget %.0f", s12.VRAMMiB, b12)
	}
	if s12.EstTPS < 20 || s12.CtxPerSlot < s12Static.CtxPerSlot {
		t.Fatalf("12GB cached (%+v) should meet MinTPS and beat/match static (%+v)", s12, s12Static)
	}

	// 12 GB card with tighter host RAM (~8 GB avail -> ~6 GB after OS reserve -> maxN=20): hybrid mode.
	r12LowRAM := Room{VRAMTotal: 12288, Others: 800, GameReserve: 1500, RAMAvail: 8200, SpeedScale: 0.5}
	s12Hybrid, err := Choose(fp, r12LowRAM, game)
	if err != nil {
		t.Fatalf("12GB hybrid choose: %v", err)
	}
	if s12Hybrid.NCpuMoe <= 10 || s12Hybrid.NCpuMoe >= 30 || s12Hybrid.MoeCacheMiB < 1536 {
		t.Fatalf("12GB low-RAM expected hybrid cache (10 < ncmoe < 30, cache >= 1536), got %+v", s12Hybrid)
	}
	if s12Hybrid.MoeCacheCPUShare <= 0 {
		t.Fatalf("12GB hybrid (~40%% fill) expected positive cpu_share, got %.2f", s12Hybrid.MoeCacheCPUShare)
	}

	// 8 GB card (budget ~5580 MiB): dynamic cache with cpu_share=0.75, faster than static.
	r8 := Room{VRAMTotal: 8192, Others: 600, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 0.5}
	s8Static, _ := Choose(fp, r8, Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20})
	s8, err := Choose(fp, r8, game)
	if err != nil {
		t.Fatalf("8GB cached choose: %v", err)
	}
	b8, _, _ := r8.Budget()
	if s8.NCpuMoe != 30 || s8.MoeCacheMiB < 1792 || s8.MoeCacheCPUShare != 0.75 {
		t.Fatalf("8GB expected ncmoe=30 cache>=1792 cpu_share=0.75, got %+v", s8)
	}
	if float64(s8.VRAMMiB) > b8+1 {
		t.Fatalf("8GB cached vram %d exceeds budget %.0f", s8.VRAMMiB, b8)
	}
	if s8.EstTPS <= s8Static.EstTPS {
		t.Fatalf("8GB cached EstTPS %.1f should beat static %.1f", s8.EstTPS, s8Static.EstTPS)
	}

	// 6 GB card (budget ~3532 MiB): leftover VRAM is below the 22% thrash floor -> falls back to static.
	r6 := Room{VRAMTotal: 6144, Others: 600, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 0.5}
	s6, err := Choose(fp, r6, game)
	if err != nil {
		t.Fatalf("6GB choose: %v", err)
	}
	if s6.MoeCacheMiB != 0 || s6.MoeCacheCPUShare != 0 {
		t.Fatalf("6GB below thrash floor must fall back to static (no cache), got %+v", s6)
	}
}

func TestMoeCacheGuards(t *testing.T) {
	fp := campfireFootprint()
	game := Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20, MoeCache: true}

	// Unified memory: never offloads or caches.
	rUni := Room{VRAMTotal: 16384, Others: 800, GameReserve: 1500, RAMAvail: 16384, Unified: true}
	if s, err := Choose(fp, rUni, game); err == nil && (s.NCpuMoe != 0 || s.MoeCacheMiB != 0) {
		t.Fatalf("unified memory must not use MoE cache: %+v", s)
	}

	// Whole: true never offloads or caches.
	wWhole := game
	wWhole.Whole = true
	r12 := Room{VRAMTotal: 12288, Others: 800, GameReserve: 1500, RAMAvail: 24000}
	if s, err := Choose(fp, r12, wWhole); err == nil && (s.NCpuMoe != 0 || s.MoeCacheMiB != 0) {
		t.Fatalf("Whole=true must not use MoE cache: %+v", s)
	}

	// Dense model: never caches.
	dense := Footprint{FixedMiB: 6000, PerTokenMiB: 0.01, ScratchMiB: 60, KVType: "q4_0"}
	if s, err := Choose(dense, r12, game); err != nil || s.MoeCacheMiB != 0 {
		t.Fatalf("dense model should not use MoE cache: %+v err=%v", s, err)
	}

	// Fragmented card (LargestBlock): cache buffer must never exceed LargestBlock.
	rFrag := Room{VRAMTotal: 12288, Others: 800, GameReserve: 1500, RAMAvail: 24000, LargestBlock: 3200}
	sFrag, err := Choose(fp, rFrag, game)
	if err != nil {
		t.Fatalf("fragmented 12GB choose: %v", err)
	}
	if sFrag.MoeCacheMiB > 3200 {
		t.Fatalf("cache %d exceeded LargestBlock 3200", sFrag.MoeCacheMiB)
	}
	if lg, err := fp.Largest(sFrag); err != nil || lg > 3200 {
		t.Fatalf("Largest(%+v) = %.1f (err=%v), want <= 3200", sFrag, lg, err)
	}

	// Nearly-whole card (static only moves 1 layer at full fixed ctx): keep static, don't pull 30 layers to RAM.
	// Full 3x65536 needs ~12174 MiB; budget 12100 fits at nStatic=1 (12174 - 245.5 + 125 = 12053.5).
	rAlmost := Room{VRAMTotal: 12100, Margin: -1, RAMAvail: 24000, SpeedScale: 1.0}
	wFixed := Wants{Slots: 3, MinSlots: 3, CtxMax: 65536, CtxFloor: 65536, KVType: "q4_0", MinTPS: 20, MoeCache: true}
	sAlmost, err := Choose(fp, rAlmost, wFixed)
	if err != nil {
		t.Fatalf("almost-whole choose: %v", err)
	}
	if sAlmost.NCpuMoe != 1 || sAlmost.MoeCacheMiB != 0 {
		t.Fatalf("nStatic=1 at full ctx should prefer static over 30-layer host RAM copy, got %+v", sAlmost)
	}
}

func TestMoeCacheArgsAndString(t *testing.T) {
	got := Args(Shape{Slots: 3, CtxPerSlot: 65536, NCpuMoe: 30, MoeCacheMiB: 4352, KVType: "q4_0"})
	want := []string{"-ngl", "999", "-np", "3", "-c", "196608", "--n-cpu-moe", "30", "--moe-cache-mib", "4352", "-ctk", "q4_0", "-ctv", "q4_0"}
	if !slices.Equal(got, want) {
		t.Fatalf("Args (cpu_share 0) = %v, want %v", got, want)
	}

	gotShare := Args(Shape{Slots: 3, CtxPerSlot: 16384, NCpuMoe: 30, MoeCacheMiB: 2304, MoeCacheCPUShare: 0.75, KVType: "q4_0"})
	wantShare := []string{"-ngl", "999", "-np", "3", "-c", "49152", "--n-cpu-moe", "30", "--moe-cache-mib", "2304", "--moe-cache-cpu-share", "0.75", "-ctk", "q4_0", "-ctv", "q4_0"}
	if !slices.Equal(gotShare, wantShare) {
		t.Fatalf("Args (cpu_share 0.75) = %v, want %v", gotShare, wantShare)
	}

	if s := (Shape{Slots: 3, CtxPerSlot: 16384, NCpuMoe: 30, MoeCacheMiB: 2304, MoeCacheCPUShare: 0.75, VRAMMiB: 5700, RAMMiB: 9057}).String(); !strings.Contains(s, "moe-cache 2304 MiB") || !strings.Contains(s, "cpu-share 0.75") {
		t.Fatalf("unexpected String(): %q", s)
	}
}

func TestMoeCacheStepDownMonotone(t *testing.T) {
	fp := campfireFootprint()
	r12 := Room{VRAMTotal: 12288, Others: 800, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 0.5}
	w := Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20, MoeCache: true}

	cur, err := Choose(fp, r12, w)
	if err != nil || cur.MoeCacheMiB == 0 {
		t.Fatalf("start shape expected cached, got %+v err=%v", cur, err)
	}
	sawCacheShrink := false
	sawCacheZero := false
	prevNeed, _, _ := fp.Need(cur)
	for step := 0; step < 200; step++ {
		next, err := StepDown(fp, cur, r12, w)
		if errors.Is(err, ErrTooBig) {
			if !sawCacheShrink || !sawCacheZero {
				t.Fatalf("StepDown ended before exercising cache shrink (%v) and clear (%v)", sawCacheShrink, sawCacheZero)
			}
			return
		}
		if err != nil {
			t.Fatalf("step %d unexpected err: %v", step, err)
		}
		need, _, err := fp.Need(next)
		if err != nil {
			t.Fatalf("Need(next): %v", err)
		}
		if need >= prevNeed {
			t.Fatalf("step %d not strictly monotone: prev=%+v (%.1f) -> next=%+v (%.1f)", step, cur, prevNeed, next, need)
		}
		if !better(cur, next) {
			t.Fatalf("step %d violated better(cur, next): cur=%+v next=%+v", step, cur, next)
		}
		if cur.MoeCacheMiB > 0 && next.MoeCacheMiB > 0 && next.MoeCacheMiB < cur.MoeCacheMiB {
			sawCacheShrink = true
		}
		if cur.MoeCacheMiB > 0 && next.MoeCacheMiB == 0 {
			sawCacheZero = true
		}
		cur = next
		prevNeed = need
	}
	t.Fatalf("StepDown did not terminate in 200 steps; last=%+v", cur)
}

func TestMoeCacheMissRetryAndGrow(t *testing.T) {
	fp := campfireFootprint()
	r12 := Room{VRAMTotal: 12288, Others: 800, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 0.5}
	w := Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20, MoeCache: true}

	cur, err := Choose(fp, r12, w)
	if err != nil || cur.MoeCacheMiB < 4096 {
		t.Fatalf("initial choose: %+v err=%v", cur, err)
	}
	curNeed, _, _ := fp.Need(cur)

	// Small load OOM (400 MiB): shrinks MoeCacheMiB directly without losing ctx.
	retry1, err := MissRetry(fp, cur, 400, r12, w)
	if err != nil {
		t.Fatalf("MissRetry(400): %v", err)
	}
	r1Need, _, _ := fp.Need(retry1)
	if retry1.CtxPerSlot != cur.CtxPerSlot || retry1.MoeCacheMiB >= cur.MoeCacheMiB || r1Need >= curNeed-400 {
		t.Fatalf("MissRetry(400) expected cache-only shrink >= 400 MiB: cur=%+v (%.0f) -> retry=%+v (%.0f)", cur, curNeed, retry1, r1Need)
	}
	if !better(cur, retry1) {
		t.Fatalf("MissRetry must satisfy better(cur, retry)")
	}

	// Huge load OOM exceeding entire cache (5000 MiB): drops cache AND shrinks ctx.
	retry2, err := MissRetry(fp, cur, 5000, r12, w)
	if err != nil {
		t.Fatalf("MissRetry(5000): %v", err)
	}
	r2Need, _, _ := fp.Need(retry2)
	if retry2.MoeCacheMiB != 0 || r2Need >= curNeed-4000 {
		t.Fatalf("MissRetry(5000) expected cache cleared + ctx shrunk: cur=%+v -> retry=%+v", cur, retry2)
	}

	// Grow: small +100 MiB VRAM wobble must NOT trigger a restart (256 MiB quantization).
	rWobble := r12
	rWobble.Others -= 100
	if _, grew, err := Grow(fp, cur, rWobble, w); err != nil || grew {
		t.Fatalf("100 MiB wobble should not trigger Grow: grew=%v err=%v", grew, err)
	}

	// Grow: 12 GB -> 16 GB frees enough room to grow from cached MoE to whole-on-GPU!
	r16 := Room{VRAMTotal: 16303, Others: 800, GameReserve: 1500, RAMAvail: 24000, SpeedScale: 1.0}
	grown, grew, err := Grow(fp, cur, r16, w)
	if err != nil || !grew || grown.NCpuMoe != 0 || grown.MoeCacheMiB != 0 {
		t.Fatalf("Grow to 16GB expected whole-on-GPU, got grew=%v shape=%+v err=%v", grew, grown, err)
	}

	// Grow from static offload to cached MoE when room now enables MoeCache.
	sStatic, _ := Choose(fp, r12, Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0", MinTPS: 20})
	grownCache, grewCache, err := Grow(fp, sStatic, r12, w)
	if err != nil || !grewCache || grownCache.MoeCacheMiB == 0 {
		t.Fatalf("Grow from static to cached MoE expected grew=true with cache, got grew=%v shape=%+v err=%v", grewCache, grownCache, err)
	}
}

func TestMoeCacheBookCalibrateAndMark(t *testing.T) {
	seed := campfireFootprint()
	seed.Basis = Predicted
	book := &Book{}
	key := BookKey("sha", "NVIDIA GeForce RTX 5080", "cuda-linux-x64@b13171-easy5")

	// Real measured RTX 5080 reading from Sweep 2: 3x8192 q4_0, ncmoe=30, cache=4419 -> 7688 MiB peak.
	sCached := Shape{Slots: 3, CtxPerSlot: 8192, NCpuMoe: 30, MoeCacheMiB: 4419, KVType: "q4_0"}
	cal, err := book.CalibrateCard(key, seed, sCached, 7688, 10657, time.Unix(1000, 0))
	if err != nil {
		t.Fatalf("CalibrateCard: %v", err)
	}
	if !cal.Taken() {
		t.Fatalf("expected Taken, got %s", cal)
	}
	if math.Abs(cal.ImpliedFixedMiB-seed.FixedMiB) > 100 {
		t.Fatalf("ImpliedFixedMiB %.1f too far from seed %.1f", cal.ImpliedFixedMiB, seed.FixedMiB)
	}

	// Book.Mark matches exact MoeCacheMiB and does NOT confuse uncached or different cache size.
	marked := book.Mark(key, sCached)
	if marked.VRAMBasis != Measured || marked.VRAMMiB != 7688 || marked.HostMiB != 10657 {
		t.Fatalf("Mark(exact) = %+v", marked)
	}
	otherCache := sCached
	otherCache.MoeCacheMiB = 2304
	if m2 := book.Mark(key, otherCache); m2.VRAMBasis == Measured {
		t.Fatalf("Mark must not match different MoeCacheMiB: %+v", m2)
	}
	uncached := sCached
	uncached.MoeCacheMiB = 0
	if m3 := book.Mark(key, uncached); m3.VRAMBasis == Measured {
		t.Fatalf("Mark must not match uncached shape: %+v", m3)
	}
}
