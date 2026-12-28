package probe

import "testing"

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
