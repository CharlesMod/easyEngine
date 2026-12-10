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
		{"rtx4090-other", probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4090", ComputeCap: "8.9"}, GPUFamilyOther},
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
	if !slices.Contains(p100.Env, "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16") || !slices.Contains(p100.Env, "GGML_CUDA_GRAPH_OPT=1") {
		t.Fatalf("p100 env = %v", p100.Env)
	}

	// Explicit override must win.
	ov := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"}, "cuda", []string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16"})
	if slices.Contains(ov.Env, "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32") {
		t.Fatalf("override violated: %v", ov.Env)
	}
	if !slices.Contains(ov.Env, "GGML_CUDA_GRAPH_OPT=1") {
		t.Fatalf("non-overridden env missing: %v", ov.Env)
	}

	// Non-CUDA backend gets nothing.
	if vk := GPUAccel(probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"}, "vulkan", nil); len(vk.Env) != 0 {
		t.Fatalf("non-cuda env = %v", vk.Env)
	}
}
