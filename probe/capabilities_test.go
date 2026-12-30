package probe

import (
	"context"
	"testing"
)

func TestLivePeakBandwidthGBs(t *testing.T) {
	cases := []struct {
		name  string
		bus   int
		clock int
		want  float64
	}{
		{"p40-gddr5", 384, 3615, 347.0},
		{"p100-hbm2", 4096, 715, 732.2},
		{"rtx5080-gddr7", 256, 15001, 960.1},
		{"gtx1080-gddr5x", 256, 5005, 320.3},
		{"gtx1650ti-gddr6", 128, 6001, 192.0},
		{"zero", 0, 5000, 0},
	}
	for _, tc := range cases {
		if got := LivePeakBandwidthGBs(tc.bus, tc.clock); got != tc.want {
			t.Errorf("%s: LivePeakBandwidthGBs(%d, %d) = %.1f, want %.1f", tc.name, tc.bus, tc.clock, got, tc.want)
		}
	}
}

func TestPCIeEffectiveBandwidth(t *testing.T) {
	// Idle RTX 5080 reports Gen1x16 current, Gen5x16 max -> must evaluate Gen5x16 (~63 GB/s).
	bw := GPU{PCIeGen: 1, PCIeWidth: 16, PCIeMaxGen: 5, PCIeMaxWidth: 16}
	if gen := EffectivePCIeGen(bw); gen != 5 {
		t.Fatalf("rtx5080 eff gen = %d, want 5", gen)
	}
	if w := EffectivePCIeWidth(bw); w != 16 {
		t.Fatalf("rtx5080 eff width = %d, want 16", w)
	}
	if gbps := PCIeBandwidthGBs(EffectivePCIeGen(bw), EffectivePCIeWidth(bw)); gbps < 60 || gbps > 65 {
		t.Fatalf("rtx5080 pcie bw = %.2f GB/s, want ~63", gbps)
	}

	// P100 in a physically wired x8 slot reports Gen3x8 current, Gen3x16 max -> must keep x8 (~7.88 GB/s).
	p100 := GPU{PCIeGen: 3, PCIeWidth: 8, PCIeMaxGen: 3, PCIeMaxWidth: 16}
	if w := EffectivePCIeWidth(p100); w != 8 {
		t.Fatalf("p100 x8 riser eff width = %d, want 8", w)
	}
	if gbps := PCIeBandwidthGBs(EffectivePCIeGen(p100), EffectivePCIeWidth(p100)); gbps < 7.5 || gbps > 8.2 {
		t.Fatalf("p100 x8 pcie bw = %.2f GB/s, want ~7.88", gbps)
	}
}

func TestDeriveCapabilitiesAndTopology(t *testing.T) {
	p100 := DeriveCapabilities(GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0"})
	if !p100.HasFastFP16 || p100.HasDP4A || p100.SlowFP16 || !p100.HasCUDAGraphs || p100.HasPDL {
		t.Fatalf("p100 caps = %+v", p100)
	}
	p40 := DeriveCapabilities(GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"})
	if p40.HasFastFP16 || !p40.HasDP4A || !p40.SlowFP16 || !p40.HasCUDAGraphs || p40.HasPDL {
		t.Fatalf("p40 caps = %+v", p40)
	}
	gtx1650 := DeriveCapabilities(GPU{Vendor: "nvidia", Name: "NVIDIA GeForce GTX 1650 Ti", ComputeCap: "7.5"})
	if !gtx1650.HasFastFP16 || !gtx1650.HasDP4A || gtx1650.HasTensorCores || !gtx1650.HasCUDAGraphs {
		t.Fatalf("gtx1650ti caps = %+v", gtx1650)
	}
	future := DeriveCapabilities(GPU{Vendor: "nvidia", Name: "NVIDIA Future RTX 7090", ComputeCap: "13.0"})
	if !future.HasFastFP16 || !future.HasDP4A || !future.HasTensorCores || !future.HasCUDAGraphs || !future.HasPDL {
		t.Fatalf("future unknown card caps = %+v", future)
	}

	n0, n1 := 0, 1
	epona := []GPU{
		{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0", PeakBWGbps: 732.2, PCIeGen: 3, PCIeWidth: 8, PCIeMaxGen: 3, PCIeMaxWidth: 16, NUMANode: &n0},
		{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0", PeakBWGbps: 732.2, PCIeGen: 3, PCIeWidth: 16, PCIeMaxGen: 3, PCIeMaxWidth: 16, NUMANode: &n1},
	}
	topo := AnalyzeTopology(epona)
	if !topo.CrossSocket || topo.AllNVLink || topo.VRAMToPCIeRatio < 90 || topo.Fingerprint == "" {
		t.Fatalf("epona topo = %+v", topo)
	}

	// Bidirectional NVLink pair: AllNVLink is true and fingerprint differs from PCIe-only.
	nvlinkPair := []GPU{
		{Index: 0, Vendor: "nvidia", Name: "NVIDIA RTX 3090", ComputeCap: "8.6", VRAMTotalMiB: 24576, PeakBWGbps: 936, PCIeGen: 4, PCIeWidth: 16, NVLinkPeers: []int{1}},
		{Index: 1, Vendor: "nvidia", Name: "NVIDIA RTX 3090", ComputeCap: "8.6", VRAMTotalMiB: 24576, PeakBWGbps: 936, PCIeGen: 4, PCIeWidth: 16, NVLinkPeers: []int{0}},
	}
	pciePair := []GPU{
		{Index: 0, Vendor: "nvidia", Name: "NVIDIA RTX 3090", ComputeCap: "8.6", VRAMTotalMiB: 24576, PeakBWGbps: 936, PCIeGen: 4, PCIeWidth: 16},
		{Index: 1, Vendor: "nvidia", Name: "NVIDIA RTX 3090", ComputeCap: "8.6", VRAMTotalMiB: 24576, PeakBWGbps: 936, PCIeGen: 4, PCIeWidth: 16},
	}
	topoNVL := AnalyzeTopology(nvlinkPair)
	topoPCIe := AnalyzeTopology(pciePair)
	if !topoNVL.AllNVLink || topoPCIe.AllNVLink {
		t.Fatalf("expected nvlink=%v pcie=%v", topoNVL.AllNVLink, topoPCIe.AllNVLink)
	}
	if topoNVL.Fingerprint == topoPCIe.Fingerprint {
		t.Fatalf("NVLink and PCIe fingerprints must differ: %s", topoNVL.Fingerprint)
	}

	// Partial / asymmetric NVLink (only one direction or missing third peer) must keep AllNVLink false.
	asym := []GPU{
		{Index: 0, Vendor: "nvidia", Name: "NVIDIA A100", ComputeCap: "8.0", NVLinkPeers: []int{1}},
		{Index: 1, Vendor: "nvidia", Name: "NVIDIA A100", ComputeCap: "8.0"},
	}
	if AnalyzeTopology(asym).AllNVLink {
		t.Fatalf("asymmetric NVLink peers must not mark AllNVLink true")
	}
}

func TestArchGatingBlackwellAndAMDRDNA(t *testing.T) {
	// NVIDIA Blackwell sm_120+ vs sm_100 datacenter vs Ada/Hopper/Ampere.
	for _, tc := range []struct {
		name string
		gpu  GPU
		want bool
	}{
		{"rtx5080-cc", GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0"}, true},
		{"gb10-cc", GPU{Vendor: "nvidia", Name: "NVIDIA GB10", ComputeCap: "12.1"}, true},
		{"future-cc13", GPU{Vendor: "nvidia", Name: "NVIDIA Next", ComputeCap: "13.0"}, true},
		{"rtx5090-name-fallback", GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5090"}, true},
		{"rtx-pro-6000-blackwell", GPU{Vendor: "nvidia", Name: "NVIDIA RTX PRO 6000 Blackwell"}, true},
		{"b200-sm100-cc", GPU{Vendor: "nvidia", Name: "NVIDIA B200", ComputeCap: "10.0"}, false},
		{"b200-name-only", GPU{Vendor: "nvidia", Name: "NVIDIA B200"}, false},
		{"gb200-name-only", GPU{Vendor: "nvidia", Name: "NVIDIA GB200"}, false},
		{"rtx4090-ada", GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4090", ComputeCap: "8.9"}, false},
		{"h100-hopper", GPU{Vendor: "nvidia", Name: "NVIDIA H100", ComputeCap: "9.0"}, false},
		{"amd-not-blackwell", GPU{Vendor: "amd", Name: "AMD Radeon RX 9070 XT", GFXArch: "gfx1201"}, false},
	} {
		if got := IsBlackwellSM120(tc.gpu); got != tc.want {
			t.Errorf("%s: IsBlackwellSM120 = %v, want %v", tc.name, got, tc.want)
		}
	}

	// AMD RDNA 2-4 vs RDNA 1 / Vega / CDNA / NVIDIA.
	for _, tc := range []struct {
		name string
		gpu  GPU
		want bool
	}{
		{"rdna2-gfx1030", GPU{Vendor: "amd", Name: "AMD Radeon RX 6800 XT", GFXArch: "gfx1030"}, true},
		{"rdna3-gfx1100", GPU{Vendor: "amd", Name: "AMD Radeon RX 7900 XTX", GFXArch: "gfx1100"}, true},
		{"rdna35-strix-halo", GPU{Vendor: "amd", Name: "AMD Radeon 8060S", GFXArch: "gfx1151"}, true},
		{"rdna4-gfx1201", GPU{Vendor: "amd", Name: "AMD Radeon RX 9070 XT", GFXArch: "gfx1201"}, true},
		{"rdna4-name-only", GPU{Vendor: "amd", Name: "AMD Radeon RX 9070 XT"}, true},
		{"rdna1-gfx1010", GPU{Vendor: "amd", Name: "AMD Radeon RX 5700 XT", GFXArch: "gfx1010"}, false},
		{"cdna-mi250", GPU{Vendor: "amd", Name: "AMD Instinct MI250X", GFXArch: "gfx90a"}, false},
		{"cdna3-mi300x", GPU{Vendor: "amd", Name: "AMD Instinct MI300X", GFXArch: "gfx942"}, false},
		{"vega-gfx900", GPU{Vendor: "amd", Name: "AMD Radeon RX Vega 64", GFXArch: "gfx900"}, false},
		{"nvidia-not-amd", GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0"}, false},
	} {
		if got := IsAMDRDNA2To4(tc.gpu); got != tc.want {
			t.Errorf("%s: IsAMDRDNA2To4 = %v, want %v (arch=%q)", tc.name, got, tc.want, AMDGFXArch(tc.gpu))
		}
	}
}

func TestProbeSysfsAMDPCIeAndKFDGFXArch(t *testing.T) {
	f := &fake{
		goos: "linux", goarch: "amd64", cpus: 16,
		files: map[string]string{
			"/proc/meminfo":                                    "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\n",
			"/proc/cpuinfo":                                    "model name\t: AMD Ryzen 9 9950X\nflags\t\t: avx2\n",
			"/sys/class/drm/card1/device/vendor":               "0x1002\n",
			"/sys/class/drm/card1/device/mem_info_vram_total":  "17179869184\n",
			"/sys/class/drm/card1/device/mem_info_vram_used":   "1073741824\n",
			"/sys/class/drm/card1/device/product_name":         "AMD Radeon RX 9070 XT\n",
			"/sys/class/drm/card1/device/current_link_speed":   "2.5 GT/s PCIe\n",
			"/sys/class/drm/card1/device/max_link_speed":       "32.0 GT/s PCIe\n",
			"/sys/class/drm/card1/device/current_link_width":   "16\n",
			"/sys/class/drm/card1/device/max_link_width":       "16\n",
			"/sys/class/drm/card1/device/uevent":               "PCI_SLOT_NAME=0000:03:00.0\n",
			"/sys/class/drm/card1/device/numa_node":            "0\n",
			"/sys/class/kfd/kfd/topology/nodes/1/properties":   "gfx_target_version 120001\ndomain 0\nlocation_id 768\n",
		},
	}
	hw, err := ProbeWith(context.Background(), f)
	if err != nil {
		t.Fatalf("ProbeWith: %v", err)
	}
	if len(hw.GPUs) != 1 {
		t.Fatalf("got %d GPUs, want 1", len(hw.GPUs))
	}
	g := hw.GPUs[0]
	if g.Vendor != "amd" || g.GFXArch != "gfx1201" || !IsAMDRDNA2To4(g) {
		t.Fatalf("AMD GPU arch probe failed: %+v", g)
	}
	if g.PCIeMaxGen != 5 || g.PCIeWidth != 16 || g.PCIeBWGbps < 60 || g.PeakBWGbps != 640 {
		t.Fatalf("AMD GPU PCIe/BW probe failed: %+v", g)
	}
}

func TestEstimateLinkBudget(t *testing.T) {
	// Fast PCIe Gen5x16 + 8-core Ryzen DDR5 desktop.
	hwFast := Hardware{Arch: "amd64", CPUName: "AMD Ryzen 7 9800X3D", Cores: 16, PhysicalCores: 8, AVX2: true, RAMTotalMiB: 65536}
	g5080 := GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0", PeakBWGbps: 960, PCIeGen: 1, PCIeMaxGen: 5, PCIeWidth: 16, PCIeMaxWidth: 16}
	lbFast := EstimateLinkBudget(hwFast, g5080)
	if !lbFast.HasPCIe || !lbFast.HasHostCPU {
		t.Fatalf("expected both PCIe and HostCPU telemetry: %+v", lbFast)
	}
	if lbFast.PCIeBWGbps < 60 || lbFast.HostRAMBWGbps < 40 || lbFast.HostRAMBWGbps > 70 {
		t.Fatalf("unexpected fast link budget: %+v", lbFast)
	}

	// Narrow PCIe Gen3x8 + multi-channel EPYC host -> CPUOverPCIe should be much higher than Gen5x16.
	hwServer := Hardware{Arch: "amd64", CPUName: "AMD EPYC 9354", Cores: 64, PhysicalCores: 32, L3Cores: 8, AVX2: true, RAMTotalMiB: 262144}
	gP100 := GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0", PeakBWGbps: 732, PCIeGen: 3, PCIeMaxGen: 3, PCIeWidth: 8, PCIeMaxWidth: 16}
	lbNarrow := EstimateLinkBudget(hwServer, gP100)
	if lbNarrow.CPUOverPCIe <= lbFast.CPUOverPCIe*5 {
		t.Fatalf("expected narrow PCIe + EPYC CPUOverPCIe (%.2f) >> Gen5x16 desktop (%.2f)", lbNarrow.CPUOverPCIe, lbFast.CPUOverPCIe)
	}
}
