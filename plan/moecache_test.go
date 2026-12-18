package plan

import (
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
)

func TestPlanUsesMoeCacheOnMidrangeGPUs(t *testing.T) {
	c := testCatalog()
	game := fit.Wants{Slots: 3, MinSlots: 1, CtxMax: 65536, CtxFloor: 8192, KVType: "q4_0"}

	// 12 GB discrete NVIDIA: Campfire-26B gets full 3x65536 with dynamic GPU MoE cache and "yes".
	hw12 := hwNvidia(12288, 800, 24000, "NVIDIA GeForce RTX 4070")
	p12 := Plan(c, hw12, game, 1500, func(catalog.Model) bool { return false })
	v12 := verdicts(p12)["gemma4-rp-maxxed-q3kxl"]
	if p12.Recommended != "gemma4-rp-maxxed-q3kxl" || v12.Fits != "yes" {
		t.Fatalf("12GB expected Campfire recommended yes, got rec=%q v=%+v", p12.Recommended, v12)
	}
	if v12.Shape.CtxPerSlot != 65536 || v12.Shape.NCpuMoe != 30 || v12.Shape.MoeCacheMiB < 4096 {
		t.Fatalf("12GB expected 3x65536 ncmoe=30 cache>=4096, got %+v", v12.Shape)
	}
	if !strings.Contains(v12.Why, "MoE GPU cache") {
		t.Fatalf("12GB Why should describe MoE GPU cache, got %q", v12.Why)
	}

	// 8 GB discrete NVIDIA: E4B stays recommended ("yes"), while Campfire-26B uses MoE cache + cpu_share=0.75.
	hw8 := hwNvidia(8192, 600, 24000, "NVIDIA GeForce RTX 3060 Ti")
	p8 := Plan(c, hw8, game, 1500, func(catalog.Model) bool { return false })
	v8 := verdicts(p8)["gemma4-rp-maxxed-q3kxl"]
	if p8.Recommended != "gemma4-e4b-rp-q40" || v8.Fits != "tight" {
		t.Fatalf("8GB expected E4B recommended and Campfire tight, got rec=%q v=%+v", p8.Recommended, v8)
	}
	if v8.Shape.NCpuMoe != 30 || v8.Shape.MoeCacheMiB < 1792 || v8.Shape.MoeCacheCPUShare != 0.75 {
		t.Fatalf("8GB Campfire expected ncmoe=30 cache>=1792 cpu_share=0.75, got %+v", v8.Shape)
	}

	// 6 GB discrete NVIDIA: below the 22% thrash floor, Campfire falls back to plain static offload.
	hw6 := hwNvidia(6144, 600, 24000, "NVIDIA GeForce RTX 2060")
	p6 := Plan(c, hw6, game, 1500, func(catalog.Model) bool { return false })
	v6 := verdicts(p6)["gemma4-rp-maxxed-q3kxl"]
	if v6.Shape.MoeCacheMiB != 0 {
		t.Fatalf("6GB below thrash floor must not enable MoE cache, got %+v", v6.Shape)
	}

	// Unified memory (Apple Silicon): never uses MoE cache.
	apple := probe.Hardware{
		OS: "darwin", Arch: "arm64", RAMTotalMiB: 24576, RAMAvailMiB: 18000, DiskFreeMiB: 500000,
		GPUs: []probe.GPU{{Name: "Apple M4", Vendor: "apple", VRAMTotalMiB: 18432, UnifiedMemory: true, Source: "sysctl"}},
	}
	pApple := Plan(c, apple, game, 1500, func(catalog.Model) bool { return false })
	if v := verdicts(pApple)["gemma4-rp-maxxed-q3kxl"]; v.Shape.MoeCacheMiB != 0 {
		t.Fatalf("unified memory must not enable MoE cache, got %+v", v.Shape)
	}
}
