package probe

import (
	"math"
	"strings"
)

type bwEntry struct {
	match string
	gbps  float64
}

// Ordered most-specific first so "rtx 5070 ti" matches before "rtx 5070",
// "gtx 1080 ti" before "gtx 1080", "p100-pcie-12gb" before "p100", etc.
var peakBWTable = []bwEntry{
	// Blackwell (RTX 50-series / RTX PRO / Datacenter)
	{"b200", 8000},
	{"gb200", 8000},
	{"b100", 8000},
	{"rtx pro 6000", 1792},
	{"rtx pro 5000", 1344},
	{"rtx pro 4500", 896},
	{"rtx pro 4000", 672},
	{"rtx 5090", 1792},
	{"rtx 5080", 960},
	{"rtx 5070 ti", 896},
	{"rtx 5070", 672},
	{"rtx 5060 ti", 448},
	{"rtx 5060", 448},

	// Hopper / Ada Lovelace
	{"h200", 4800},
	{"h100", 3350},
	{"l40s", 864},
	{"l40", 864},
	{"rtx 6000 ada", 960},
	{"rtx 5000 ada", 576},
	{"rtx 4500 ada", 432},
	{"rtx 4000 ada", 360},
	{"rtx 2000 ada", 224},
	{"rtx 4090", 1008},
	{"rtx 4080 super", 736},
	{"rtx 4080", 716.8},
	{"rtx 4070 ti super", 672.3},
	{"rtx 4070 ti", 504.2},
	{"rtx 4070 super", 504.2},
	{"rtx 4070", 504.2},
	{"rtx 4060 ti", 288},
	{"rtx 4060", 272},

	// Ampere
	{"a100-sxm4-80gb", 2039},
	{"a100-pcie-80gb", 1935},
	{"a100 80gb", 1935},
	{"a100", 1555},
	{"a6000", 768},
	{"a5000", 768},
	{"a4000", 448},
	{"rtx 3090 ti", 1008},
	{"rtx 3090", 936.2},
	{"rtx 3080 ti", 912.4},
	{"rtx 3080", 760.3},
	{"rtx 3070 ti", 608.3},
	{"rtx 3070", 448},
	{"rtx 3060 ti", 448},
	{"rtx 3060", 360},
	{"rtx 3050", 224},

	// Turing
	{"rtx 2080 ti", 616},
	{"rtx 2080 super", 496},
	{"rtx 2080", 448},
	{"rtx 2070", 448},
	{"rtx 2060", 336},
	{"gtx 1660 ti", 288},
	{"gtx 1660", 192},
	{"gtx 1650 ti", 192},
	{"gtx 1650", 192},
	{"tesla t4", 300},

	// Volta / Pascal
	{"v100", 900},
	{"p100-pcie-12gb", 549},
	{"p100", 732},
	{"p40", 346},
	{"p6000", 432},
	{"p5000", 288},
	{"p4000", 243},
	{"tesla p4", 192},
	{"titan xp", 547.7},
	{"titan x", 480},
	{"gtx 1080 ti", 484},
	{"gtx 1080", 320},
	{"gtx 1070 ti", 256},
	{"gtx 1070", 256},
	{"gtx 1060", 192},

	// AMD RDNA 4 / RDNA 3.5 / RDNA 3 / RDNA 2
	{"rx 9070 xt", 640},
	{"rx 9070", 640},
	{"rx 9060 xt", 320},
	{"rx 9060", 320},
	{"radeon 8060s", 256},
	{"radeon 8050s", 256},
	{"rx 7900 xtx", 960},
	{"rx 7900 xt", 800},
	{"rx 7900 gre", 576},
	{"rx 7800 xt", 624},
	{"rx 7700 xt", 432},
	{"rx 7600 xt", 288},
	{"rx 7600", 288},
	{"radeon pro w7900", 864},
	{"radeon pro w7800", 576},
	{"rx 6950 xt", 576},
	{"rx 6900 xt", 512},
	{"rx 6800 xt", 512},
	{"rx 6800", 512},
	{"rx 6750 xt", 432},
	{"rx 6700 xt", 384},
	{"rx 6700", 320},
	{"rx 6650 xt", 280},
	{"rx 6600 xt", 256},
	{"rx 6600", 224},
	{"radeon pro w6800", 512},

	// Apple Silicon unified memory bandwidth
	{"m4 max", 546},
	{"m4 pro", 273},
	{"m4", 120},
	{"m3 ultra", 800},
	{"m3 max", 400},
	{"m3 pro", 150},
	{"m3", 100},
	{"m2 ultra", 800},
	{"m2 max", 400},
	{"m2 pro", 200},
	{"m2", 100},
	{"m1 ultra", 800},
	{"m1 max", 400},
	{"m1 pro", 200},
	{"m1", 68.25},
}

// PeakBandwidthGBs returns the nominal peak memory bandwidth in GB/s for a known GPU name,
// or 0 when the card is not recognized.
func PeakBandwidthGBs(name string) float64 {
	s := strings.ToLower(strings.TrimSpace(name))
	if s == "" {
		return 0
	}
	for _, e := range peakBWTable {
		if strings.Contains(s, e.match) {
			return e.gbps
		}
	}
	return 0
}

// EffectiveBandwidthGBs returns the decode memory throughput in GB/s implied by reading
// activeWeightsMiB of model weights per generated token at decodeTokPerS tokens/sec.
func EffectiveBandwidthGBs(activeWeightsMiB, decodeTokPerS float64) float64 {
	if activeWeightsMiB <= 0 || decodeTokPerS <= 0 {
		return 0
	}
	activeGB := (activeWeightsMiB * (1 << 20)) / 1e9
	return math.Round(activeGB*decodeTokPerS*10) / 10
}

// BandwidthEfficiencyPct returns effectiveGBs / peakGBs as a percentage rounded to one decimal.
func BandwidthEfficiencyPct(effectiveGBs, peakGBs float64) float64 {
	if effectiveGBs <= 0 || peakGBs <= 0 {
		return 0
	}
	return math.Round((effectiveGBs/peakGBs)*1000) / 10
}
