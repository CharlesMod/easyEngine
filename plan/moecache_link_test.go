package plan

import (
	"testing"

	"github.com/CharlesMod/easyEngine/probe"
)

func TestRecommendedMoECacheCPUShare(t *testing.T) {
	// Missing PCIe telemetry returns ok=false so callers keep core/fit fallback unchanged.
	hwNoPCIe := probe.Hardware{Arch: "amd64", CPUName: "AMD Ryzen 7 9800X3D", Cores: 16, PhysicalCores: 8, AVX2: true}
	if _, ok := RecommendedMoECacheCPUShare(hwNoPCIe, probe.GPU{Vendor: "nvidia", Name: "RTX 4070"}, 4096, 30, 245); ok {
		t.Fatal("expected ok=false when PCIe telemetry is absent")
	}
	if _, ok := RecommendedMoECacheCPUShare(hwNoPCIe, probe.GPU{PCIeGen: 4, PCIeWidth: 16}, 0, 30, 245); ok {
		t.Fatal("expected ok=false when cacheMiB == 0")
	}

	hwDesktop := probe.Hardware{Arch: "amd64", CPUName: "AMD Ryzen 7 9800X3D", Cores: 16, PhysicalCores: 8, AVX2: true, RAMTotalMiB: 65536}
	hwWeakCPU := probe.Hardware{Arch: "amd64", CPUName: "Intel Core i3-8100", Cores: 4, PhysicalCores: 4, AVX2: false, RAMTotalMiB: 16384}
	hwServer := probe.Hardware{Arch: "amd64", CPUName: "AMD EPYC 9354", Cores: 64, PhysicalCores: 32, L3Cores: 8, AVX2: true, RAMTotalMiB: 262144}

	// 1. Tight 8 GB card on PCIe Gen4 x8 (~15.75 GB/s) running 35B MoE (25% cache fill) -> high CPU share (~0.70-0.85).
	gGen4x8 := probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4060", PeakBWGbps: 272, PCIeGen: 4, PCIeWidth: 8, PCIeMaxGen: 4, PCIeMaxWidth: 8}
	shTightNarrow, ok := RecommendedMoECacheCPUShare(hwDesktop, gGen4x8, 2500, 40, 250)
	if !ok || shTightNarrow < 0.65 || shTightNarrow > 0.85 {
		t.Fatalf("8GB Gen4x8 tight fill share = %.2f (ok=%v), want [0.65, 0.85]", shTightNarrow, ok)
	}

	// 2. 16 GB Blackwell card on PCIe Gen5 x16 (~63 GB/s) with 80% cache fill -> low CPU share (~0.15-0.30).
	gGen5x16 := probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", PeakBWGbps: 960, PCIeGen: 1, PCIeWidth: 16, PCIeMaxGen: 5, PCIeMaxWidth: 16}
	shRoomyFast, ok := RecommendedMoECacheCPUShare(hwDesktop, gGen5x16, 8000, 40, 250)
	if !ok || shRoomyFast < 0.10 || shRoomyFast > 0.35 {
		t.Fatalf("16GB Gen5x16 high fill share = %.2f (ok=%v), want [0.10, 0.35]", shRoomyFast, ok)
	}

	// 3. Same tight fill, but weak 4-core CPU on Gen5 x16 -> lower CPU share than desktop on Gen4 x8.
	shWeakCPU, ok := RecommendedMoECacheCPUShare(hwWeakCPU, gGen5x16, 2500, 40, 250)
	if !ok || shWeakCPU >= shTightNarrow {
		t.Fatalf("weak CPU on Gen5x16 (%.2f) should use much less CPU share than desktop on Gen4x8 (%.2f)", shWeakCPU, shTightNarrow)
	}

	// 4. Narrow Gen3 x8 + 32-core EPYC -> strongly favors CPU compute for misses (clamped <= 0.85).
	gGen3x8 := probe.GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", PeakBWGbps: 732, PCIeGen: 3, PCIeWidth: 8, PCIeMaxGen: 3, PCIeMaxWidth: 16}
	shEPYC, ok := RecommendedMoECacheCPUShare(hwServer, gGen3x8, 3000, 40, 250)
	if !ok || shEPYC < 0.75 || shEPYC > 0.85 {
		t.Fatalf("EPYC + Gen3x8 share = %.2f (ok=%v), want [0.75, 0.85]", shEPYC, ok)
	}
}
