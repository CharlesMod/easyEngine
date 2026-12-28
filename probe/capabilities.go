package probe

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// GPUCapabilities captures hardware traits derived from compute capability, vendor, and
// interconnect topology so runtime tuning keys off physical capabilities rather than card names.
type GPUCapabilities struct {
	HasFastFP16    bool `json:"has_fast_fp16"`
	SlowFP16       bool `json:"slow_fp16,omitempty"`
	HasDP4A        bool `json:"has_dp4a"`
	HasTensorCores bool `json:"has_tensor_cores"`
	HasCUDAGraphs  bool `json:"has_cuda_graphs"`
	HasPDL         bool `json:"has_pdl"`
}

// TopologySummary describes the multi-GPU interconnect and bandwidth balance of a card set.
type TopologySummary struct {
	CardCount       int     `json:"card_count"`
	CrossSocket     bool    `json:"cross_socket"`
	AllNVLink       bool    `json:"all_nvlink,omitempty"`
	MinPCIeBWGbps   float64 `json:"min_pcie_bw_gbps,omitempty"`
	MinPeakBWGbps   float64 `json:"min_peak_bw_gbps,omitempty"`
	TotalPeakBWGbps float64 `json:"total_peak_bw_gbps,omitempty"`
	VRAMToPCIeRatio float64 `json:"vram_to_pcie_ratio,omitempty"`
	Fingerprint     string  `json:"fingerprint"`
}

// ParseComputeCap parses an NVIDIA compute capability string like "6.1" or "12.0".
func ParseComputeCap(s string) (maj, min int, ok bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, 0, false
	}
	parts := strings.SplitN(s, ".", 2)
	if len(parts) != 2 {
		return 0, 0, false
	}
	a, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
	b, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err1 != nil || err2 != nil || a <= 0 || b < 0 {
		return 0, 0, false
	}
	return a, b, true
}

// DeriveCapabilities computes architecture traits for g from ComputeCap (preferred) or vendor/name fallback.
func DeriveCapabilities(g GPU) GPUCapabilities {
	vendor := strings.ToLower(strings.TrimSpace(g.Vendor))
	name := strings.ToLower(strings.TrimSpace(g.Name))

	if vendor == "apple" {
		return GPUCapabilities{
			HasFastFP16: true,
		}
	}

	if vendor == "" || vendor == "nvidia" {
		if maj, min, ok := ParseComputeCap(g.ComputeCap); ok {
			caps := GPUCapabilities{
				HasCUDAGraphs: maj >= 6,
				HasDP4A:       maj > 6 || (maj == 6 && min >= 1),
				HasPDL:        maj >= 9,
			}
			switch {
			case maj == 6 && min == 0:
				// Pascal GP100: native 2:1 FP16 without hardware DP4A or Tensor Cores.
				caps.HasFastFP16 = true
			case maj == 6 && min >= 1:
				// Pascal GP102/GP104/GP106: fast DP4A INT8, 1/64 FP16 throughput.
				caps.SlowFP16 = true
			case maj >= 7:
				caps.HasFastFP16 = true
				// Turing GTX 16xx (sm_75) lacks Tensor Cores despite sm_75 compute capability.
				if !(maj == 7 && min == 5 && strings.Contains(name, "gtx 16")) {
					caps.HasTensorCores = true
				}
			}
			return caps
		}

		// Name fallback only when compute capability is unavailable.
		switch {
		case strings.Contains(name, "p100"):
			return GPUCapabilities{HasFastFP16: true, HasCUDAGraphs: true}
		case strings.Contains(name, "p40"),
			strings.Contains(name, "p4 "), strings.HasSuffix(name, " p4"),
			strings.Contains(name, "gtx 10"),
			strings.Contains(name, "titan x"), strings.Contains(name, "titan xp"),
			strings.Contains(name, "quadro p"):
			return GPUCapabilities{SlowFP16: true, HasDP4A: true, HasCUDAGraphs: true}
		case strings.Contains(name, "rtx 50"),
			strings.Contains(name, "rtx pro 6000"), strings.Contains(name, "rtx pro 5000"),
			strings.Contains(name, "rtx pro 4500"), strings.Contains(name, "rtx pro 4000"),
			strings.Contains(name, "blackwell"),
			strings.Contains(name, "h100"), strings.Contains(name, "h200"),
			strings.Contains(name, "b100"), strings.Contains(name, "b200"),
			strings.Contains(name, "gb10"), strings.Contains(name, "gb200"):
			return GPUCapabilities{HasFastFP16: true, HasDP4A: true, HasTensorCores: true, HasCUDAGraphs: true, HasPDL: true}
		case strings.Contains(name, "rtx "), strings.Contains(name, "a100"), strings.Contains(name, "v100"),
			strings.Contains(name, "l40"), strings.Contains(name, "tesla t4"):
			return GPUCapabilities{HasFastFP16: true, HasDP4A: true, HasTensorCores: true, HasCUDAGraphs: true}
		case strings.Contains(name, "gtx 16"):
			return GPUCapabilities{HasFastFP16: true, HasDP4A: true, HasCUDAGraphs: true}
		}
	}

	return GPUCapabilities{}
}

// EffectivePCIeGen returns the active link generation accounting for idle ASPM downclocking:
// PCIe power management drops link generation at idle (e.g. Gen5 -> Gen1), so the max
// negotiated generation reflects actual load speed.
func EffectivePCIeGen(g GPU) int {
	if g.PCIeMaxGen > g.PCIeGen {
		return g.PCIeMaxGen
	}
	return g.PCIeGen
}

// EffectivePCIeWidth returns the physical lane width of the slot/riser. PCIe does not narrow
// lanes during idle power saving, so a current width smaller than card max (e.g. x8 in an x16
// card) reflects actual physical wiring.
func EffectivePCIeWidth(g GPU) int {
	if g.PCIeWidth > 0 {
		if g.PCIeMaxWidth > 0 && g.PCIeWidth > g.PCIeMaxWidth {
			return g.PCIeMaxWidth
		}
		return g.PCIeWidth
	}
	return g.PCIeMaxWidth
}

// PCIeBandwidthGBs returns the approximate unidirectional payload bandwidth (GB/s) for a PCIe link.
func PCIeBandwidthGBs(gen, width int) float64 {
	if gen <= 0 || width <= 0 {
		return 0
	}
	var perLane float64
	switch gen {
	case 1:
		perLane = 0.250
	case 2:
		perLane = 0.500
	case 3:
		perLane = 0.9846
	case 4:
		perLane = 1.9692
	case 5:
		perLane = 3.9385
	case 6:
		perLane = 7.5625
	default:
		if gen > 6 {
			perLane = 7.5625 * math.Pow(2, float64(gen-6))
		}
	}
	return math.Round(perLane*float64(width)*100) / 100
}

// LivePeakBandwidthGBs computes theoretical peak VRAM bandwidth (GB/s) directly from the
// hardware memory bus width (bits) and max effective memory clock (MHz):
//
//	GB/s = (busWidthBits / 8) * (maxMemClockMHz * 2) / 1000
//
// Verified against hardware across GDDR5 (P40: 384b @ 3615 MHz -> 347.0 GB/s),
// HBM2 (P100: 4096b @ 715 MHz -> 732.2 GB/s), and GDDR7 (RTX 5080: 256b @ 15001 MHz -> 960.1 GB/s).
func LivePeakBandwidthGBs(busWidthBits, maxMemClockMHz int) float64 {
	if busWidthBits <= 0 || maxMemClockMHz <= 0 {
		return 0
	}
	gbps := (float64(busWidthBits) / 8.0) * (float64(maxMemClockMHz) * 2.0) / 1000.0
	return math.Round(gbps*10) / 10
}

// AnalyzeTopology summarizes interconnect balance, NUMA socket spread, and a stable hardware
// fingerprint for a set of GPUs.
func AnalyzeTopology(gpus []GPU) TopologySummary {
	t := TopologySummary{CardCount: len(gpus)}
	if len(gpus) == 0 {
		return t
	}
	numaSeen := map[int]bool{}
	h := sha256.New()
	for _, g := range gpus {
		bw := g.PeakBWGbps
		if bw <= 0 {
			bw = PeakBandwidthGBs(g.Name)
		}
		if bw > 0 {
			t.TotalPeakBWGbps += bw
			if t.MinPeakBWGbps == 0 || bw < t.MinPeakBWGbps {
				t.MinPeakBWGbps = bw
			}
		}
		pbw := g.PCIeBWGbps
		if pbw <= 0 {
			pbw = PCIeBandwidthGBs(EffectivePCIeGen(g), EffectivePCIeWidth(g))
		}
		if pbw > 0 && (t.MinPCIeBWGbps == 0 || pbw < t.MinPCIeBWGbps) {
			t.MinPCIeBWGbps = pbw
		}
		numa := -1
		if g.NUMANode != nil {
			numa = *g.NUMANode
			if numa >= 0 {
				numaSeen[numa] = true
			}
		}
		fmt.Fprintf(h, "%s|%s|%s|%d|%d|%d|%d|%d\n",
			strings.ToLower(g.Vendor),
			strings.ToLower(strings.TrimSpace(g.Name)),
			strings.TrimSpace(g.ComputeCap),
			g.VRAMTotalMiB,
			g.MemBusWidth,
			EffectivePCIeGen(g),
			EffectivePCIeWidth(g),
			numa,
		)
	}
	t.CrossSocket = len(numaSeen) > 1
	t.AllNVLink = allPairsNVLink(gpus)
	t.TotalPeakBWGbps = math.Round(t.TotalPeakBWGbps*10) / 10
	if t.MinPeakBWGbps > 0 && t.MinPCIeBWGbps > 0 {
		t.VRAMToPCIeRatio = math.Round((t.MinPeakBWGbps/t.MinPCIeBWGbps)*10) / 10
	}
	if t.AllNVLink {
		fmt.Fprintln(h, "nvlink=all")
	}
	t.Fingerprint = hex.EncodeToString(h.Sum(nil))[:16]
	return t
}

func allPairsNVLink(gpus []GPU) bool {
	if len(gpus) <= 1 {
		return false
	}
	hasPeer := func(peers []int, target int) bool {
		for _, p := range peers {
			if p == target {
				return true
			}
		}
		return false
	}
	for i := 0; i < len(gpus); i++ {
		for j := i + 1; j < len(gpus); j++ {
			if !hasPeer(gpus[i].NVLinkPeers, gpus[j].Index) || !hasPeer(gpus[j].NVLinkPeers, gpus[i].Index) {
				return false
			}
		}
	}
	return true
}
