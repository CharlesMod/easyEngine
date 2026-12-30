package probe

import (
	"context"
	"testing"
)

func TestPeakBandwidthGBs(t *testing.T) {
	cases := []struct {
		name string
		want float64
	}{
		{"Tesla P100-PCIE-16GB", 732},
		{"Tesla P100-PCIE-12GB", 549},
		{"Tesla P40", 346},
		{"NVIDIA GeForce RTX 5080", 960},
		{"NVIDIA GeForce RTX 5090", 1792},
		{"NVIDIA GeForce GTX 1080 Ti", 484},
		{"NVIDIA GeForce GTX 1080", 320},
		{"NVIDIA GeForce GTX 1650 Ti", 192},
		{"Apple M3 Max", 400},
		{"AMD Radeon RX 9070 XT", 640},
		{"AMD Radeon RX 7900 XTX", 960},
		{"AMD Radeon RX 6800 XT", 512},
		{"AMD Radeon 8060S", 256},
		{"Unknown GPU 9000", 0},
		{"", 0},
	}
	for _, tc := range cases {
		if got := PeakBandwidthGBs(tc.name); got != tc.want {
			t.Errorf("PeakBandwidthGBs(%q) = %.1f, want %.1f", tc.name, got, tc.want)
		}
	}
}

func TestEffectiveBandwidthAndEfficiency(t *testing.T) {
	// 16950 MiB (~17.77 GB) at 14.04 tok/s -> ~249.5 GB/s; against 346 GB/s -> ~72.1%.
	eff := EffectiveBandwidthGBs(16950, 14.04)
	if eff < 249.0 || eff > 250.0 {
		t.Fatalf("EffectiveBandwidthGBs = %.1f, want ~249.5", eff)
	}
	pct := BandwidthEfficiencyPct(eff, 346)
	if pct < 71.9 || pct > 72.3 {
		t.Fatalf("BandwidthEfficiencyPct = %.1f, want ~72.1", pct)
	}
	if EffectiveBandwidthGBs(0, 10) != 0 || EffectiveBandwidthGBs(1000, 0) != 0 {
		t.Fatalf("zero inputs must return 0")
	}
	if BandwidthEfficiencyPct(100, 0) != 0 || BandwidthEfficiencyPct(0, 346) != 0 {
		t.Fatalf("zero inputs must return 0")
	}
}

func TestProbeNvidiaTelemetry(t *testing.T) {
	f := &fake{
		goos: "linux", goarch: "amd64", cpus: 8,
		files: map[string]string{
			"/proc/meminfo": "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\n",
			"/proc/cpuinfo": "model name\t: Test CPU\nflags\t\t: avx2\n",
		},
		cmds: map[string]string{
			"nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits": "0, Tesla P100-PCIE-16GB, 16384, 512\n1, NVIDIA GeForce RTX 5080, 16303, 15131\n",
			"nvidia-smi --query-gpu=compute_cap --format=csv,noheader":                                 "6.0\n12.0\n",
			"nvidia-smi --query-gpu=utilization.memory,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits": "42, 3, 16\n[N/A], 5, 16\n",
		},
	}
	hw, err := ProbeWith(context.Background(), f)
	if err != nil {
		t.Fatalf("ProbeWith: %v", err)
	}
	if len(hw.GPUs) != 2 {
		t.Fatalf("got %d GPUs, want 2", len(hw.GPUs))
	}
	g0, g1 := hw.GPUs[0], hw.GPUs[1]
	if g0.PeakBWGbps != 732 || g0.MemUtilPct == nil || *g0.MemUtilPct != 42 || g0.PCIeGen != 3 || g0.PCIeWidth != 16 {
		t.Fatalf("gpu0 telemetry mismatch: %+v", g0)
	}
	if g1.PeakBWGbps != 960 || g1.MemUtilPct != nil || g1.PCIeGen != 5 || g1.PCIeWidth != 16 {
		t.Fatalf("gpu1 telemetry mismatch: %+v", g1)
	}
}
