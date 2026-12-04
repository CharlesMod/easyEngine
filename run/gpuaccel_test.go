package run

import (
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/probe"
)

func TestGPUAccelProfiles(t *testing.T) {
	cases := []struct {
		name     string
		gpu      probe.GPU
		accel    string
		existing []string
		wantFam  GPUFamily
		wantEnv  []string
	}{
		{
			name:    "RTX 5080 Blackwell by compute_cap",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0"},
			accel:   "cuda",
			wantFam: GPUFamilyBlackwell,
			wantEnv: []string{"GGML_CUDA_GRAPH_OPT=1", "GGML_CUDA_PDL=1"},
		},
		{
			name:    "RTX 5090 Blackwell by name fallback",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5090"},
			accel:   "cuda",
			wantFam: GPUFamilyBlackwell,
			wantEnv: []string{"GGML_CUDA_GRAPH_OPT=1", "GGML_CUDA_PDL=1"},
		},
		{
			name:    "Tesla P40 Pascal DP4A by compute_cap",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"},
			accel:   "cuda",
			wantFam: GPUFamilyPascalDP4A,
			wantEnv: []string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32", "GGML_CUDA_GRAPH_OPT=1"},
		},
		{
			name:    "GTX 1080 Ti Pascal DP4A by name",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce GTX 1080 Ti"},
			accel:   "cuda",
			wantFam: GPUFamilyPascalDP4A,
			wantEnv: []string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32", "GGML_CUDA_GRAPH_OPT=1"},
		},
		{
			name:    "Tesla P100 Pascal FP16 separate from P40",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "Tesla P100-PCIE-16GB", ComputeCap: "6.0"},
			accel:   "cuda",
			wantFam: GPUFamilyPascalFP16,
			wantEnv: []string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16", "GGML_CUDA_GRAPH_OPT=1"},
		},
		{
			name:     "Explicit caller env overrides auto tuning",
			gpu:      probe.GPU{Vendor: "nvidia", Name: "Tesla P40", ComputeCap: "6.1"},
			accel:    "cuda",
			existing: []string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE=auto"},
			wantFam:  GPUFamilyPascalDP4A,
			wantEnv:  []string{"GGML_CUDA_GRAPH_OPT=1"},
		},
		{
			name:    "Non-CUDA backend gets no CUDA env",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0"},
			accel:   "vulkan",
			wantFam: GPUFamilyOther,
			wantEnv: nil,
		},
		{
			name:    "Ampere/Ada stays default",
			gpu:     probe.GPU{Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4090", ComputeCap: "8.9"},
			accel:   "cuda",
			wantFam: GPUFamilyOther,
			wantEnv: nil,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := GPUAccel(tc.gpu, tc.accel, tc.existing)
			if got.Family != tc.wantFam {
				t.Fatalf("Family = %q, want %q", got.Family, tc.wantFam)
			}
			if strings.Join(got.Env, ",") != strings.Join(tc.wantEnv, ",") {
				t.Fatalf("Env = %v, want %v", got.Env, tc.wantEnv)
			}
		})
	}
}
