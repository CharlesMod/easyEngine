package run

import (
	"fmt"
	"strings"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/plan"
	"github.com/CharlesMod/easyEngine/probe"
)

// GPUFamily classifies NVIDIA GPUs whose llama.cpp runtime acceleration knobs differ meaningfully.
type GPUFamily string

const (
	GPUFamilyOther      GPUFamily = ""
	GPUFamilyPascalFP16 GPUFamily = "pascal-fp16" // sm_60: Tesla P100 (fast 2:1 FP16 + HBM2, no DP4A)
	GPUFamilyPascalDP4A GPUFamily = "pascal-dp4a" // sm_61: Tesla P40, GTX 10-series, Titan Xp, Quadro P* (fast DP4A, 1/64 FP16)
	GPUFamilyCUDAModern GPUFamily = "cuda-modern" // sm_70..sm_89: Volta, Turing, Ampere, Ada (fast FP16 + DP4A + CUDA graphs)
	GPUFamilyHopper     GPUFamily = "hopper"      // sm_90: H100/H200 (PDL + Tensor Cores + CUDA graphs)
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
	if maj, min, ok := probe.ParseComputeCap(g.ComputeCap); ok {
		switch {
		case maj == 6 && min == 0:
			return GPUFamilyPascalFP16
		case maj == 6 && min >= 1:
			return GPUFamilyPascalDP4A
		case maj >= 10:
			return GPUFamilyBlackwell
		case maj == 9:
			return GPUFamilyHopper
		case maj >= 7:
			return GPUFamilyCUDAModern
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
	case strings.Contains(name, "h100"), strings.Contains(name, "h200"):
		return GPUFamilyHopper
	case strings.Contains(name, "rtx "), strings.Contains(name, "gtx 16"),
		strings.Contains(name, "a100"), strings.Contains(name, "v100"),
		strings.Contains(name, "l40"), strings.Contains(name, "tesla t4"):
		return GPUFamilyCUDAModern
	}
	return GPUFamilyOther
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

// GPUAccel returns automatic llama.cpp runtime acceleration settings derived from the GPU's
// physical capabilities (compute capability / ISA traits) rather than hardcoded card names.
// Any env var already set in existingEnv is left untouched so explicit overrides always win.
func GPUAccel(g probe.GPU, accel string, existingEnv []string) AccelPlan {
	if accel != "cuda" {
		return AccelPlan{}
	}
	caps := probe.DeriveCapabilities(g)
	fam := ClassifyGPU(g)
	if !caps.HasCUDAGraphs && !caps.SlowFP16 && !caps.HasFastFP16 && !caps.HasPDL {
		return AccelPlan{}
	}
	var want [][2]string
	switch {
	case caps.SlowFP16:
		// Pascal sm_61 (P40 / GTX 10-series): fast DP4A INT8, 1/64 FP16 throughput.
		// Force FP32 cuBLAS compute so BF16/F16 layers never fall into slow FP16 GEMM.
		want = append(want, [2]string{"GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32"})
	case caps.HasFastFP16 && !caps.HasDP4A:
		// Pascal sm_60 (Tesla P100): native 2:1 FP16 without hardware DP4A.
		// llama.cpp already selects FP16 cuBLAS while respecting GGML_PREC_F32 ops;
		// ALGO6 avoids long-chain FP16 accumulation drift and FA_GEMM_PREC=32 guards FA precision.
		want = append(want,
			[2]string{"GGML_CUDA_CUBLAS_ALGO_PASCAL", "6"},
			[2]string{"GGML_CUDA_FA_GEMM_PREC", "32"},
		)
	}
	if caps.HasCUDAGraphs {
		// Any sm_60+ CUDA GPU benefits from CUDA graph optimization on decode/MoE chains.
		// Never emit GGML_CUDA_P2P=1 automatically (cross-socket UPI/QPI P2P regresses).
		want = append(want, [2]string{"GGML_CUDA_GRAPH_OPT", "1"})
	}
	if caps.HasPDL {
		// Hopper/Blackwell (sm_90+): Programmatic Dependent Launch overlaps dependent kernels.
		want = append(want, [2]string{"GGML_CUDA_PDL", "1"})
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

// GPUAccelForGPUs computes automatic llama.cpp CUDA acceleration settings for a single GPU or
// multi-GPU card set. Beyond GPUAccel's per-architecture flags, it enables GGML_CUDA_P2P=1
// strictly when NVML has confirmed active bidirectional NVLink P2P between every pair in gpus
// (never on PCIe or cross-socket UPI/QPI setups). Explicit env vars in existingEnv always win.
func GPUAccelForGPUs(gpus []probe.GPU, accel string, existingEnv []string) AccelPlan {
	if len(gpus) == 0 {
		return AccelPlan{}
	}
	plan := GPUAccel(gpus[0], accel, existingEnv)
	if accel == "cuda" && len(gpus) > 1 {
		topo := probe.AnalyzeTopology(gpus)
		if topo.AllNVLink && !hasEnvKey(existingEnv, "GGML_CUDA_P2P") && !hasEnvKey(plan.Env, "GGML_CUDA_P2P") {
			plan.Env = append(plan.Env, "GGML_CUDA_P2P=1")
			if plan.Note == "" {
				plan.Note = "nvlink-p2p: GGML_CUDA_P2P=1"
			} else {
				plan.Note += " GGML_CUDA_P2P=1 (nvlink-p2p)"
			}
		}
	}
	return plan
}

// RecommendedUBatch returns an architecture-aware microbatch size (-ub) when the caller did not
// pin one explicitly.
func RecommendedUBatch(fam GPUFamily, ctxPerSlot, headroomMiB int) int {
	if ctxPerSlot < 4096 {
		return 512
	}
	switch fam {
	case GPUFamilyPascalFP16:
		if headroomMiB >= 2048 {
			return 2048
		}
	case GPUFamilyBlackwell, GPUFamilyHopper, GPUFamilyCUDAModern:
		if headroomMiB >= 3072 {
			return 2048
		}
		if headroomMiB >= 1024 {
			return 1024
		}
	}
	return 512
}

// RecommendedUBatchFor derives microbatch size directly from probed GPU capabilities and headroom.
func RecommendedUBatchFor(g probe.GPU, ctxPerSlot, headroomMiB int) int {
	if ctxPerSlot < 4096 {
		return 512
	}
	caps := probe.DeriveCapabilities(g)
	if caps.SlowFP16 {
		return 512
	}
	if caps.HasFastFP16 && !caps.HasDP4A {
		if headroomMiB >= 2048 {
			return 2048
		}
		return 512
	}
	if caps.HasTensorCores || caps.HasFastFP16 {
		if headroomMiB >= 3072 {
			return 2048
		}
		if headroomMiB >= 1024 {
			return 1024
		}
	}
	return 512
}

// PreferLayerSplit reports whether balanced multi-GPU placement should default to --split-mode layer
// instead of --split-mode tensor for this GPU family and model type.
func PreferLayerSplit(fam GPUFamily, moe bool) bool {
	return fam == GPUFamilyPascalFP16 && moe
}

// PreferLayerSplitFor uses probed GPU capabilities and interconnect topology to decide whether
// balanced multi-GPU placement should prefer --split-mode layer over --split-mode tensor.
// High-bandwidth cards over narrow/cross-socket PCIe (VRAM/PCIe ratio >= 50) or sm_60 cards
// avoid AllReduce stalls on MoE decode by defaulting to layer split.
func PreferLayerSplitFor(gpus []probe.GPU, moe bool) bool {
	if !moe || len(gpus) <= 1 {
		return false
	}
	topo := probe.AnalyzeTopology(gpus)
	if topo.AllNVLink {
		// Confirmed bidirectional NVLink provides high-bandwidth P2P AllReduce without PCIe stalls.
		return false
	}
	for _, g := range gpus {
		caps := probe.DeriveCapabilities(g)
		if caps.HasFastFP16 && !caps.HasDP4A {
			return true
		}
	}
	return topo.CrossSocket && topo.VRAMToPCIeRatio >= 50
}

// PreferF16KV reports whether an unspecified KV cache type should prefer f16 on this GPU family.
func PreferF16KV(fam GPUFamily, hasMTP bool) bool {
	return fam == GPUFamilyPascalFP16 && !hasMTP
}

// PreferF16KVFor uses probed GPU capabilities to decide whether non-MTP KV cache should default
// to f16 (true on NVIDIA fast-FP16 GPUs without hardware DP4A, e.g. sm_60; Apple Metal keeps q8_0).
func PreferF16KVFor(g probe.GPU, hasMTP bool) bool {
	if hasMTP {
		return false
	}
	if g.Vendor != "" && !strings.EqualFold(g.Vendor, "nvidia") {
		return false
	}
	caps := probe.DeriveCapabilities(g)
	return caps.HasFastFP16 && !caps.HasDP4A
}

// GPUPolicyAudit summarizes the automatic detection and optimization decisions for a machine.
type GPUPolicyAudit struct {
	CPUName         string                `json:"cpu_name,omitempty"`
	LogicalCores    int                   `json:"logical_cores,omitempty"`
	PhysicalCores   int                   `json:"physical_cores,omitempty"`
	L3Cores         int                   `json:"l3_cores,omitempty"`
	HybridCPU       bool                  `json:"hybrid_cpu,omitempty"`
	FullGPUThreads  int                   `json:"full_gpu_threads,omitempty"`
	OffloadThreads  int                   `json:"offload_threads,omitempty"`
	Topology         probe.TopologySummary `json:"topology"`
	LinkBudget       *probe.LinkBudget     `json:"link_budget,omitempty"`
	MoECacheCPUShare *float64              `json:"moe_cache_cpu_share,omitempty"`
	GPUs             []probe.GPU           `json:"gpus"`
	AccelEnv        []string              `json:"accel_env,omitempty"`
	Family          GPUFamily             `json:"family,omitempty"`
	MoESplitMode    string                `json:"moe_split_mode"`
	DenseSplitMode  string                `json:"dense_split_mode"`
	NonMTPKV        string                `json:"non_mtp_kv"`
	UBatchTight     int                   `json:"ubatch_tight_512mib"`
	UBatchMedium    int                   `json:"ubatch_medium_1536mib"`
	UBatchRoomy     int                   `json:"ubatch_roomy_4096mib"`
	Notes           []string              `json:"notes,omitempty"`
}

// AuditHardware explains every hardware-derived tuning parameter easyEngine will pick for hw.
func AuditHardware(hw probe.Hardware) GPUPolicyAudit {
	var cudaGPUs []probe.GPU
	for _, g := range hw.GPUs {
		if strings.EqualFold(g.Vendor, "nvidia") {
			cudaGPUs = append(cudaGPUs, g)
		}
	}
	gpus := hw.GPUs
	accel := "metal"
	if len(cudaGPUs) > 0 {
		gpus = cudaGPUs
		accel = "cuda"
	}
	topo := probe.AnalyzeTopology(gpus)
	fullT, _ := RecommendedThreads(hw, fit.Shape{})
	offT, _ := RecommendedThreads(hw, fit.Shape{NCpuMoe: 1})
	out := GPUPolicyAudit{
		CPUName:        hw.CPUName,
		LogicalCores:   hw.Cores,
		PhysicalCores:  hw.PhysicalCores,
		L3Cores:        hw.L3Cores,
		HybridCPU:      hw.HybridCPU,
		FullGPUThreads: fullT,
		OffloadThreads: offT,
		Topology:       topo,
		GPUs:           gpus,
		MoESplitMode:   "none",
		DenseSplitMode: "none",
		NonMTPKV:       "q8_0",
		UBatchTight:    512,
		UBatchMedium:   512,
		UBatchRoomy:    512,
	}
	if len(gpus) == 0 {
		out.Notes = append(out.Notes, "no GPU detected; CPU backend only")
		return out
	}
	primary := gpus[0]
	out.Family = ClassifyGPU(primary)
	if accel == "cuda" {
		plan := GPUAccelForGPUs(gpus, "cuda", nil)
		out.AccelEnv = plan.Env
	}
	if PreferF16KVFor(primary, false) {
		out.NonMTPKV = "f16"
	}
	out.UBatchTight = RecommendedUBatchFor(primary, 8192, 512)
	out.UBatchMedium = RecommendedUBatchFor(primary, 8192, 1536)
	out.UBatchRoomy = RecommendedUBatchFor(primary, 8192, 4096)
	lb := probe.EstimateLinkBudget(hw, primary)
	if lb.HasPCIe || lb.HasHostCPU {
		out.LinkBudget = &lb
		if sh, ok := plan.RecommendedMoECacheCPUShare(hw, primary, 4096, 32, 256); ok {
			out.MoECacheCPUShare = &sh
		}
	}
	if len(gpus) > 1 {
		out.DenseSplitMode = "tensor"
		if PreferLayerSplitFor(gpus, true) {
			out.MoESplitMode = "layer"
		} else {
			out.MoESplitMode = "tensor"
		}
	}
	if topo.AllNVLink {
		out.Notes = append(out.Notes, "bidirectional NVLink P2P confirmed across all GPUs; GGML_CUDA_P2P=1 enabled")
	} else if topo.CrossSocket {
		out.Notes = append(out.Notes, fmt.Sprintf("cross-socket NUMA GPUs detected (min PCIe %.2f GB/s, VRAM/PCIe %.1fx); GGML_CUDA_P2P kept off", topo.MinPCIeBWGbps, topo.VRAMToPCIeRatio))
	}
	for _, g := range gpus {
		if g.PCIeWidth > 0 && g.PCIeMaxWidth > 0 && g.PCIeWidth < g.PCIeMaxWidth {
			out.Notes = append(out.Notes, fmt.Sprintf("GPU %d (%s) linked at PCIe x%d (card supports x%d, eff %.2f GB/s)", g.Index, g.Name, g.PCIeWidth, g.PCIeMaxWidth, g.PCIeBWGbps))
		}
	}
	return out
}
