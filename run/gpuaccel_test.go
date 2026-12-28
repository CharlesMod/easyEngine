package run

import (
	"slices"
	"testing"

	"github.com/CharlesMod/easyEngine/probe"
)

func TestClassifyGPU(t *testing.T) {
	cases := []struct {
		name string
		gpu  probe.GPU
		want GPUFamily
	}{
		{"rtx5080-cc", probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0"}, GPUFamilyBlackwell},
		{"b200-cc", probe.GPU{Vendor: "nvidia", Name: "NVIDIA B200", ComputeCap: "10.0"}, GPUFamilyBlackwell},
		{"rtx5080-name", probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080"}, GPUFamilyBlackwell},
		{"p40-cc", probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"}, GPUFamilyPascalDP4A},
		{"p40-name", probe.GPU{Vendor: "nvidia", Name: "Tesla P40"}, GPUFamilyPascalDP4A},
		{"gtx1080-name", probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce GTX 1080 Ti"}, GPUFamilyPascalDP4A},
		{"p100-cc", probe.GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0"}, GPUFamilyPascalFP16},
		{"p100-name", probe.GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB"}, GPUFamilyPascalFP16},
		{"rtx4090-modern", probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4090", ComputeCap: "8.9"}, GPUFamilyCUDAModern},
		{"h100-hopper", probe.GPU{Vendor: "nvidia", Name: "NVIDIA H100", ComputeCap: "9.0"}, GPUFamilyHopper},
		{"amd-other", probe.GPU{Vendor: "amd", Name: "Radeon RX 7900 XTX"}, GPUFamilyOther},
	}
	for _, tc := range cases {
		if got := ClassifyGPU(tc.gpu); got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestGPUAccel(t *testing.T) {
	bw := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0"}, "cuda", nil)
	if !slices.Contains(bw.Env, "GGML_CUDA_GRAPH_OPT=1") || !slices.Contains(bw.Env, "GGML_CUDA_PDL=1") {
		t.Fatalf("blackwell env = %v", bw.Env)
	}

	p40 := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"}, "cuda", nil)
	if !slices.Contains(p40.Env, "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32") || !slices.Contains(p40.Env, "GGML_CUDA_GRAPH_OPT=1") {
		t.Fatalf("p40 env = %v", p40.Env)
	}

	p100 := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0"}, "cuda", nil)
	for _, want := range []string{
		"GGML_CUDA_CUBLAS_ALGO_PASCAL=6",
		"GGML_CUDA_FA_GEMM_PREC=32",
		"GGML_CUDA_GRAPH_OPT=1",
	} {
		if !slices.Contains(p100.Env, want) {
			t.Fatalf("p100 env missing %q: %v", want, p100.Env)
		}
	}
	if slices.Contains(p100.Env, "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16") {
		t.Fatalf("p100 must not force GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16: %v", p100.Env)
	}
	for _, bad := range []string{"GGML_CUDA_P2P=1"} {
		if slices.Contains(p100.Env, bad) || slices.Contains(p40.Env, bad) {
			t.Fatalf("pascal must never emit %q", bad)
		}
	}

	// Explicit override must win.
	ov := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"}, "cuda", []string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16"})
	if slices.Contains(ov.Env, "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32") {
		t.Fatalf("override violated: %v", ov.Env)
	}
	if !slices.Contains(ov.Env, "GGML_CUDA_GRAPH_OPT=1") {
		t.Fatalf("non-overridden env missing: %v", ov.Env)
	}
	ovP100 := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0"}, "cuda", []string{"GGML_CUDA_CUBLAS_ALGO_PASCAL=0", "GGML_CUDA_FA_GEMM_PREC=16"})
	if slices.Contains(ovP100.Env, "GGML_CUDA_CUBLAS_ALGO_PASCAL=6") || slices.Contains(ovP100.Env, "GGML_CUDA_FA_GEMM_PREC=32") {
		t.Fatalf("p100 explicit overrides violated: %v", ovP100.Env)
	}

	// Non-CUDA backend gets nothing.
	if vk := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"}, "vulkan", nil); len(vk.Env) != 0 {
		t.Fatalf("non-cuda env = %v", vk.Env)
	}
}

func TestGPUPolicyHelpers(t *testing.T) {
	if got := RecommendedUBatch(GPUFamilyPascalFP16, 8192, 3000); got != 2048 {
		t.Errorf("sm_60 roomy ubatch = %d, want 2048", got)
	}
	if got := RecommendedUBatch(GPUFamilyPascalFP16, 8192, 512); got != 512 {
		t.Errorf("sm_60 tight ubatch = %d, want 512", got)
	}
	if got := RecommendedUBatch(GPUFamilyPascalFP16, 2048, 4096); got != 512 {
		t.Errorf("sm_60 short-ctx ubatch = %d, want 512", got)
	}
	if got := RecommendedUBatch(GPUFamilyBlackwell, 8192, 1500); got != 1024 {
		t.Errorf("blackwell medium headroom ubatch = %d, want 1024", got)
	}
	if got := RecommendedUBatch(GPUFamilyBlackwell, 8192, 4000); got != 2048 {
		t.Errorf("blackwell large headroom ubatch = %d, want 2048", got)
	}
	if got := RecommendedUBatch(GPUFamilyPascalDP4A, 8192, 4096); got != 512 {
		t.Errorf("sm_61 ubatch = %d, want 512", got)
	}

	if !PreferLayerSplit(GPUFamilyPascalFP16, true) {
		t.Errorf("sm_60 MoE should prefer layer split")
	}
	if PreferLayerSplit(GPUFamilyPascalFP16, false) {
		t.Errorf("sm_60 dense should prefer tensor split")
	}
	if PreferLayerSplit(GPUFamilyPascalDP4A, true) {
		t.Errorf("sm_61 MoE should keep tensor split")
	}

	if !PreferF16KV(GPUFamilyPascalFP16, false) {
		t.Errorf("sm_60 non-MTP should prefer f16 KV")
	}
	if PreferF16KV(GPUFamilyPascalFP16, true) {
		t.Errorf("sm_60 with MTP should not force f16 KV")
	}
	if PreferF16KV(GPUFamilyPascalDP4A, false) {
		t.Errorf("sm_61 should not force f16 KV")
	}
}

func TestGPUAccelNVLinkP2PAndSplitPolicy(t *testing.T) {
	n0, n1 := 0, 1
	nvlinkPair := []probe.GPU{
		{Index: 0, Vendor: "nvidia", Name: "NVIDIA H100", ComputeCap: "9.0", VRAMTotalMiB: 81920, PeakBWGbps: 3350, PCIeGen: 5, PCIeWidth: 16, NUMANode: &n0, NVLinkPeers: []int{1}},
		{Index: 1, Vendor: "nvidia", Name: "NVIDIA H100", ComputeCap: "9.0", VRAMTotalMiB: 81920, PeakBWGbps: 3350, PCIeGen: 5, PCIeWidth: 16, NUMANode: &n1, NVLinkPeers: []int{0}},
	}
	pcieCrossSocket := []probe.GPU{
		{Index: 0, Vendor: "nvidia", Name: "NVIDIA H100", ComputeCap: "9.0", VRAMTotalMiB: 81920, PeakBWGbps: 3350, PCIeGen: 5, PCIeWidth: 16, NUMANode: &n0},
		{Index: 1, Vendor: "nvidia", Name: "NVIDIA H100", ComputeCap: "9.0", VRAMTotalMiB: 81920, PeakBWGbps: 3350, PCIeGen: 5, PCIeWidth: 16, NUMANode: &n1},
	}

	pNVL := GPUAccelForGPUs(nvlinkPair, "cuda", nil)
	if !slices.Contains(pNVL.Env, "GGML_CUDA_P2P=1") {
		t.Fatalf("bidirectional NVLink pair must enable GGML_CUDA_P2P=1, got %v", pNVL.Env)
	}
	if PreferLayerSplitFor(nvlinkPair, true) {
		t.Fatalf("NVLink pair should keep tensor split for MoE")
	}

	// Explicit GGML_CUDA_P2P=0 override must win even on NVLink.
	pOverride := GPUAccelForGPUs(nvlinkPair, "cuda", []string{"GGML_CUDA_P2P=0"})
	if slices.Contains(pOverride.Env, "GGML_CUDA_P2P=1") {
		t.Fatalf("explicit GGML_CUDA_P2P=0 override violated: %v", pOverride.Env)
	}

	// Cross-socket PCIe without NVLink must never emit GGML_CUDA_P2P=1 and prefers layer split for MoE.
	pPCIe := GPUAccelForGPUs(pcieCrossSocket, "cuda", nil)
	if slices.Contains(pPCIe.Env, "GGML_CUDA_P2P=1") {
		t.Fatalf("PCIe pair must never enable GGML_CUDA_P2P=1: %v", pPCIe.Env)
	}
	if !PreferLayerSplitFor(pcieCrossSocket, true) {
		t.Fatalf("cross-socket PCIe high-ratio pair should prefer layer split for MoE")
	}

	// AuditHardware surfaces NVLink P2P env and tensor split.
	audit := AuditHardware(probe.Hardware{OS: "linux", Arch: "amd64", GPUs: nvlinkPair})
	if !audit.Topology.AllNVLink || audit.MoESplitMode != "tensor" || !slices.Contains(audit.AccelEnv, "GGML_CUDA_P2P=1") {
		t.Fatalf("unexpected NVLink audit: %+v", audit)
	}
}
