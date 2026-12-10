package run

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/probe"
)

// GPUFamily classifies NVIDIA GPUs whose llama.cpp runtime acceleration knobs differ meaningfully.
type GPUFamily string

const (
	GPUFamilyOther      GPUFamily = ""
	GPUFamilyPascalFP16 GPUFamily = "pascal-fp16" // sm_60: Tesla P100 (fast 2:1 FP16 + HBM2, no DP4A)
	GPUFamilyPascalDP4A GPUFamily = "pascal-dp4a" // sm_61: Tesla P40, GTX 10-series, Titan Xp, Quadro P* (fast DP4A, 1/64 FP16)
	GPUFamilyBlackwell  GPUFamily = "blackwell"   // sm_100 / sm_120+: RTX 50-series, RTX PRO Blackwell, B100/B200/GB10
)

// AccelPlan holds automatic llama-server environment variables and flags chosen for the active GPU.
type AccelPlan struct {
	Family GPUFamily
	Env    []string
	Args   []string
	Note   string
}

// ClassifyGPU identifies the GPU architecture family from ComputeCap (preferred) or Name fallback.
func ClassifyGPU(g probe.GPU) GPUFamily {
	if g.Vendor != "" && !strings.EqualFold(g.Vendor, "nvidia") {
		return GPUFamilyOther
	}
	if maj, min, ok := parseComputeCap(g.ComputeCap); ok {
		switch {
		case maj == 6 && min == 0:
			return GPUFamilyPascalFP16
		case maj == 6 && min >= 1:
			return GPUFamilyPascalDP4A
		case maj >= 10:
			return GPUFamilyBlackwell
		default:
			return GPUFamilyOther
		}
	}
	name := strings.ToLower(g.Name)
	switch {
	case strings.Contains(name, "p100"):
		return GPUFamilyPascalFP16
	case strings.Contains(name, "p40"),
		strings.Contains(name, "p4 "), strings.HasSuffix(name, " p4"),
		strings.Contains(name, "gtx 10"),
		strings.Contains(name, "titan x"), strings.Contains(name, "titan xp"),
		strings.Contains(name, "quadro p"):
		return GPUFamilyPascalDP4A
	case strings.Contains(name, "rtx 50"),
		strings.Contains(name, "rtx pro 6000"), strings.Contains(name, "rtx pro 5000"),
		strings.Contains(name, "rtx pro 4000"), strings.Contains(name, "rtx pro 4500"),
		strings.Contains(name, "blackwell"),
		strings.Contains(name, "b100"), strings.Contains(name, "b200"), strings.Contains(name, "gb10"), strings.Contains(name, "gb200"):
		return GPUFamilyBlackwell
	}
	return GPUFamilyOther
}

func parseComputeCap(s string) (maj, min int, ok bool) {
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

func hasEnvKey(env []string, key string) bool {
	prefix := key + "="
	for _, e := range env {
		if strings.HasPrefix(e, prefix) {
			return true
		}
	}
	return false
}

// GPUAccel returns automatic llama.cpp runtime acceleration settings for the selected CUDA GPU.
// Any env var already set in existingEnv is left untouched so explicit overrides always win.
func GPUAccel(g probe.GPU, accel string, existingEnv []string) AccelPlan {
	if accel != "cuda" {
		return AccelPlan{}
	}
	fam := ClassifyGPU(g)
	if fam == GPUFamilyOther {
		return AccelPlan{}
	}
	var want [][2]string
	switch fam {
	case GPUFamilyBlackwell:
		// Blackwell (sm_100/sm_120+): enable CUDA graph optimization (huge for MoE active-expert launch chains)
		// and Programmatic Dependent Launch (PDL) kernel overlap.
		want = [][2]string{
			{"GGML_CUDA_GRAPH_OPT", "1"},
			{"GGML_CUDA_PDL", "1"},
		}
	case GPUFamilyPascalDP4A:
		// Pascal sm_61 (P40 / GTX 10-series): fast DP4A INT8, 1/64 FP16 throughput.
		// Force FP32 cuBLAS compute so BF16/F16 layers (HC, norms, embeddings, output head) never fall into slow FP16 GEMM,
		// and enable CUDA graph optimization to cut MoE/MTP launch overhead.
		want = [][2]string{
			{"GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32"},
			{"GGML_CUDA_GRAPH_OPT", "1"},
		}
	case GPUFamilyPascalFP16:
		// Pascal sm_60 (Tesla P100): native 2:1 FP16 (18.7 TFLOPS) + HBM2, but NO DP4A instruction.
		// Prefer FP16 cuBLAS compute (2x faster than FP32 on sm_60) + CUDA graph optimization.
		want = [][2]string{
			{"GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f16"},
			{"GGML_CUDA_GRAPH_OPT", "1"},
		}
	}
	var env []string
	for _, kv := range want {
		if !hasEnvKey(existingEnv, kv[0]) {
			env = append(env, kv[0]+"="+kv[1])
		}
	}
	if len(env) == 0 {
		return AccelPlan{Family: fam}
	}
	cc := g.ComputeCap
	if cc == "" {
		cc = "by-name"
	}
	note := fmt.Sprintf("%s (%s, %s): %s", fam, cc, g.Name, strings.Join(env, " "))
	return AccelPlan{Family: fam, Env: env, Note: note}
}
