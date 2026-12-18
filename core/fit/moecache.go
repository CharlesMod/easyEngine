package fit

import "math"

// Dynamic GPU MoE expert cache sizing (--moe-cache-mib / --moe-cache-cpu-share, llama.cpp PR #29887).
//
// Measured on Campfire-26B (gemma4-rp-maxxed-Q3_K_XL, 30 expert layers, 7,376 MiB host experts)
// on an RTX 5080 (llama.cpp b13171-easy5 and b12651-easy1, 3 slots, q4_0 KV, official RP sampler):
//
//   - VRAM cost is linear and exact within ~16 MiB: vram(slots, ctx, nCpuMoe) + moeCacheMiB.
//   - At 60-80% of host expert bytes (4.4-5.9 GiB cache), warm hit rate reaches 93.6-97.9%,
//     delivering 2.0-3.2x the decode tok/s of static --n-cpu-moe at the same VRAM with cpu_share=0.
//   - At 25-33% (1.8-2.5 GiB cache), hit rate is 66-75% and --moe-cache-cpu-share 0.75 halves
//     PCIe miss uploads while beating static --n-cpu-moe by 1.4-2.2x on decode and +22-32% prefill.
//   - Below ~20% of host expert bytes, the cache thrashes and falls behind static --n-cpu-moe
//     (and heterogeneous single-layer quant groups drop below minimum slot count).
const (
	// moeCacheStepMiB aligns cache allocations to ~1 expert layer so small desktop VRAM
	// fluctuations do not trigger Grow reshapes, and keeps Book.Readings cleanly grouped.
	moeCacheStepMiB = 256
	// moeCacheMinFrac is the minimum cached fraction of offloaded expert bytes where dynamic
	// caching reliably outperforms static per-layer --n-cpu-moe offloading.
	moeCacheMinFrac = 0.22
	// moeCacheMaxFrac caps the cache below the full host-expert size (if nearly all layers fit
	// statically, plain GPU residency or 1 static CPU layer avoids extra host RAM).
	moeCacheMaxFrac = 0.92
	// moeCacheMinMiB prevents emitting tiny cache buffers on small MoE models.
	moeCacheMinMiB = 256
)

func alignDownStep(n, step int) int {
	if n <= 0 || step <= 0 {
		return 0
	}
	return n / step * step
}

func alignUpStep(n, step int) int {
	if n <= 0 || step <= 0 {
		return 0
	}
	return (n + step - 1) / step * step
}

// moeCacheCPUShare picks --moe-cache-cpu-share from the cached fraction of host expert bytes.
// High hit rates (>= 55% cached) stay GPU-only (0.0); tighter caches offload a rising share of
// cold misses to the CPU concurrently to cut PCIe traffic and protect hot VRAM slots.
func moeCacheCPUShare(frac float64) float64 {
	switch {
	case frac >= 0.55:
		return 0
	case frac >= 0.45:
		return 0.25
	case frac >= 0.35:
		return 0.50
	default:
		return 0.75
	}
}

// minMoeCacheMiB is the smallest worthwhile GPU MoE cache size for nCache host-resident expert
// layers: at least moeCacheMinFrac of their bytes, at least one layer's bytes (so mixed-quant
// single-layer groups still fit minimum slots), and at least moeCacheMinMiB, rounded up to step.
func minMoeCacheMiB(fp fig, nCache int) int {
	if nCache <= 0 || fp.ExpertMiBPerLayer <= 0 {
		return 0
	}
	need := math.Max(moeCacheMinFrac*float64(nCache)*fp.ExpertMiBPerLayer, fp.ExpertMiBPerLayer)
	if need < moeCacheMinMiB {
		need = moeCacheMinMiB
	}
	return alignUpStep(int(math.Ceil(need)), moeCacheStepMiB)
}

// maxMoeCacheMiB caps the cache below the total bytes of the nCache host-resident expert layers.
func maxMoeCacheMiB(fp fig, nCache int) int {
	if nCache <= 0 || fp.ExpertMiBPerLayer <= 0 {
		return 0
	}
	return alignDownStep(int(math.Floor(moeCacheMaxFrac*float64(nCache)*fp.ExpertMiBPerLayer)), moeCacheStepMiB)
}

// planMoeCache sizes the largest aligned GPU MoE cache for (slots, ctx) with nCache host-resident
// expert layers that fits within budget (and block, when > 0) and clears the thrashing floor.
func planMoeCache(fp fig, slots, ctx, nCache int, budget, block float64) (cacheMiB int, cpuShare float64, ok bool) {
	if !fp.MoE || nCache < 2 || fp.ExpertMiBPerLayer <= 0 {
		return 0, 0, false
	}
	minCache := minMoeCacheMiB(fp, nCache)
	maxCache := maxMoeCacheMiB(fp, nCache)
	if minCache <= 0 || maxCache < minCache {
		return 0, 0, false
	}
	base := fp.vram(slots, ctx, nCache)
	// Reserve staging + cuBLAS handle/compute headroom so first-prompt cuBLAS
	// initialization and large-batch layered-prefill never OOM alongside a tight
	// margin_mib (especially on older Pascal/P100 cards with Flash Attention off).
	stageHeadroom := math.Max(float64(moeCacheStepMiB), math.Ceil(fp.ExpertMiBPerLayer))
	if budget >= 10000 {
		stageHeadroom = math.Max(1024.0, math.Ceil(fp.ExpertMiBPerLayer)*2.5)
	}
	avail := budget - base - stageHeadroom
	if avail < float64(minCache) {
		return 0, 0, false
	}
	if block > 0 && avail > block {
		avail = block
	}
	cacheMiB = alignDownStep(int(math.Floor(avail)), moeCacheStepMiB)
	if cacheMiB > maxCache {
		cacheMiB = maxCache
	}
	if cacheMiB < minCache {
		return 0, 0, false
	}
	if fp.vramCached(slots, ctx, nCache, cacheMiB) > budget {
		return 0, 0, false
	}
	if block > 0 && fp.largestCached(slots, ctx, nCache, cacheMiB) > block {
		return 0, 0, false
	}
	frac := float64(cacheMiB) / (float64(nCache) * fp.ExpertMiBPerLayer)
	return cacheMiB, moeCacheCPUShare(frac), true
}

// effectiveCPULayers maps a cached MoE configuration to an equivalent static --n-cpu-moe count
// for speed estimation against TPSCurve. Continuous at frac=0 (equals nCpuMoe) and frac=1 (0);
// exponent 1.5 conservatively tracks measured 3-slot concurrent decode across 25-80% fill and
// hybrid (partial-layer) caches.
func effectiveCPULayers(fp fig, nCpuMoe, moeCacheMiB int) float64 {
	if nCpuMoe <= 0 {
		return 0
	}
	if moeCacheMiB <= 0 || fp.ExpertMiBPerLayer <= 0 {
		return float64(nCpuMoe)
	}
	frac := float64(moeCacheMiB) / (float64(nCpuMoe) * fp.ExpertMiBPerLayer)
	if frac < moeCacheMinFrac {
		return float64(nCpuMoe)
	}
	if frac >= 1 {
		return 0
	}
	return math.Pow(1-frac, 1.5) * float64(nCpuMoe)
}

// chooseMoeCache evaluates a dynamic GPU MoE cache shape at slots with nCache (= maxN) layers in
// host RAM, returning it when it outperforms the static candidate (bestStaticN, bestStaticCtx).
func (fp fig) chooseMoeCache(room roomFig, w Wants, slots, ceil, maxN int, budget, block float64, enforceSpeed bool, bestStaticN, bestStaticCtx int) (Shape, bool) {
	if !fp.MoE || maxN < 2 || fp.ExpertMiBPerLayer <= 0 {
		return Shape{}, false
	}
	nCache := maxN
	okCache := func(ctx int) bool {
		cacheMiB, _, ok := planMoeCache(fp, slots, ctx, nCache, budget, block)
		if !ok {
			return false
		}
		if enforceSpeed && fp.TPS != nil && w.MinTPS > 0 && fp.estTPSCached(nCache, cacheMiB, room.SpeedScale) < w.MinTPS {
			return false
		}
		return true
	}
	cacheCtx, ok := maxCtx(w.CtxFloor, ceil, okCache)
	if !ok {
		return Shape{}, false
	}
	cacheMiB, cpuShare, ok := planMoeCache(fp, slots, cacheCtx, nCache, budget, block)
	if !ok {
		return Shape{}, false
	}
	if bestStaticN > 0 {
		// If static offload only moves 1 layer and reaches at least the same ctx, keep static
		// rather than pulling all expert layers into host RAM for marginal decode gain.
		if bestStaticN <= 1 && bestStaticCtx >= cacheCtx {
			return Shape{}, false
		}
		// When static already reaches at least the same ctx, only pick cache if its effective
		// CPU-layer cost is strictly better than static.
		if cacheCtx <= bestStaticCtx && effectiveCPULayers(fp, nCache, cacheMiB) >= float64(bestStaticN) {
			return Shape{}, false
		}
	}
	return fp.cachedShape(w, slots, cacheCtx, nCache, cacheMiB, cpuShare), true
}
