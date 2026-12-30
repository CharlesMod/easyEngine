package plan

import (
	"math"

	"github.com/CharlesMod/easyEngine/probe"
)

// RecommendedMoECacheCPUShare computes an informed initial --moe-cache-cpu-share in [0.0, 0.85]
// for partial-offload MoE runs (nCpuMoe > 0 and cacheMiB > 0) using probed GPU VRAM bandwidth,
// PCIe host-device link bandwidth, host RAM/CPU topology, and cache fill fraction.
//
// It returns (0, false) when PCIe or host CPU telemetry is absent so callers can keep core/fit's
// baseline MoeCacheCPUShare without altering unprobed hosts.
func RecommendedMoECacheCPUShare(hw probe.Hardware, g probe.GPU, cacheMiB, nCpuMoe int, expertMiBPerLayer float64) (float64, bool) {
	if nCpuMoe <= 0 || cacheMiB <= 0 {
		return 0, false
	}
	lb := probe.EstimateLinkBudget(hw, g)
	if !lb.HasPCIe || !lb.HasHostCPU || lb.PCIeBWGbps <= 0 || lb.HostRAMBWGbps <= 0 {
		return 0, false
	}

	// Parallel miss-pipeline equilibrium: share of cache misses executed on host CPU so CPU GEMV
	// and PCIe host->device streaming finish in balance.
	sLink := lb.HostRAMBWGbps / (lb.HostRAMBWGbps + lb.PCIeBWGbps)

	// Modulate by cache fill fraction: when the GPU MoE cache holds most offloaded experts,
	// misses are rare and streaming them to GPU populates hot cache slots; when cache fill is
	// tight (e.g. 8-12 GB cards running 35B MoEs), miss traffic is heavy and saturates PCIe.
	fill := 0.50
	if expertMiBPerLayer > 0 {
		totalOffload := float64(nCpuMoe) * expertMiBPerLayer
		if totalOffload > 0 {
			fill = math.Max(0.05, math.Min(1.0, float64(cacheMiB)/totalOffload))
		}
	}
	var mod float64
	switch {
	case fill >= 0.75:
		mod = 0.45
	case fill <= 0.35:
		mod = 1.05
	default:
		t := (fill - 0.35) / 0.40
		mod = 1.0 - 0.55*t
	}
	share := sLink * mod

	// When PCIe is fast relative to VRAM (low VRAM/PCIe ratio), streaming misses over PCIe is cheap.
	if lb.VRAMToPCIeRatio > 0 && lb.VRAMToPCIeRatio < 10 {
		share *= 0.75
	}

	if share < 0.05 {
		return 0, true
	}
	if share > 0.85 {
		share = 0.85
	}
	return math.Round(share*20) / 20, true
}
