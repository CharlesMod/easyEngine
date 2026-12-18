//go:build !windows

package run_test

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/run"
)

func campfireSeed() fit.Footprint {
	return fit.Footprint{
		FixedMiB:          9961,
		PerTokenMiB:       9.973 / 1024,
		StatePerSlotMiB:   65.6,
		ScratchMiB:        60,
		MoE:               true,
		ExpertLayers:      30,
		ExpertMiBPerLayer: 245.5,
		ExpertRAMPerLayer: 301.9,
		MoESchedMiB:       125,
		HostBaseMiB:       1536,
		WeightsMiB:        9600,
		KVType:            "q4_0",
		Basis:             fit.Predicted,
		TPS: &fit.TPSCurve{Points: []fit.TPSPoint{
			{NCpuMoe: 0, TPS: 105.4},
			{NCpuMoe: 3, TPS: 70.5},
			{NCpuMoe: 6, TPS: 54.4},
			{NCpuMoe: 12, TPS: 36.2},
			{NCpuMoe: 20, TPS: 25.4},
			{NCpuMoe: 30, TPS: 15.0},
		}},
	}
}

func TestSupervisorUsesMoeCacheWhenSupported(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.Llama["FAKELLAMA_MOE_CACHE"] = "1"
	e.Llama["FAKELLAMA_VRAM_BASE_MIB"] = "10150"
	e.Llama["FAKELLAMA_VRAM_PER_TOKEN"] = "0.00974"
	e.Llama["FAKELLAMA_EXPERT_MIB"] = "245.5"
	e.Llama["FAKELLAMA_MOE_SCHED_MIB"] = "125"
	e.InstallFake()

	cfg := e.Config()
	cfg.Probe = func(context.Context) (probe.Hardware, error) {
		return probe.Hardware{
			OS: "linux", Arch: "amd64", RAMTotalMiB: 32768, RAMAvailMiB: 24000, DiskFreeMiB: 500000,
			GPUs: []probe.GPU{{Name: "NVIDIA GeForce RTX 4070", Vendor: "nvidia", VRAMTotalMiB: 12288, VRAMUsedMiB: 800}},
		}, nil
	}
	cfg.Sense = func(_ context.Context, _ []int, _ int) gpusense.Picture {
		return gpusense.Picture{
			Adapters: []gpusense.Adapter{{Index: 0, Name: "NVIDIA GeForce RTX 4070", Vendor: "nvidia", DedicatedMiB: 12288, UsedMiB: 800, Source: "nvidia-smi"}},
		}
	}
	cfg.Seed = func(catalog.Model, string, string) (fit.Footprint, error) {
		return campfireSeed(), nil
	}

	s := e.StartSup(cfg)
	testkit.WaitPhase(t, s, "ready", 15*time.Second)

	st := s.Status()
	if st.Shape == nil || st.Shape.NCpuMoe != 30 || st.Shape.MoeCacheMiB < 4096 || st.Shape.CtxPerSlot != 65536 {
		t.Fatalf("expected cached MoE shape (3x65536 ncmoe=30 cache>=4096), got %+v", st.Shape)
	}
	lines := e.Starts()
	if len(lines) != 1 || !strings.Contains(lines[0], "--n-cpu-moe 30") || !strings.Contains(lines[0], "--moe-cache-mib ") {
		t.Fatalf("expected --n-cpu-moe 30 and --moe-cache-mib in launch args: %v", lines)
	}
	// Calibration must account for MoeCacheMiB so Book.FixedMiB stays close to seed (9961 MiB).
	testkit.WaitFor(t, 3*time.Second, "calibrated book", func() bool {
		for _, c := range run.LoadState(e.Data).Book.Entries {
			if c.FixedMiB > 9500 && c.FixedMiB < 10500 {
				return true
			}
		}
		return false
	})
}

func TestSupervisorSkipsMoeCacheOnOlderBuild(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	// No FAKELLAMA_MOE_CACHE: simulates an older llama-server that does not know --moe-cache-mib.
	e.InstallFake()

	cfg := e.Config()
	cfg.Probe = func(context.Context) (probe.Hardware, error) {
		return probe.Hardware{
			OS: "linux", Arch: "amd64", RAMTotalMiB: 32768, RAMAvailMiB: 24000, DiskFreeMiB: 500000,
			GPUs: []probe.GPU{{Name: "NVIDIA GeForce RTX 4070", Vendor: "nvidia", VRAMTotalMiB: 12288, VRAMUsedMiB: 800}},
		}, nil
	}
	cfg.Sense = func(_ context.Context, _ []int, _ int) gpusense.Picture {
		return gpusense.Picture{
			Adapters: []gpusense.Adapter{{Index: 0, Name: "NVIDIA GeForce RTX 4070", Vendor: "nvidia", DedicatedMiB: 12288, UsedMiB: 800, Source: "nvidia-smi"}},
		}
	}
	cfg.Seed = func(catalog.Model, string, string) (fit.Footprint, error) {
		return campfireSeed(), nil
	}

	s := e.StartSup(cfg)
	testkit.WaitPhase(t, s, "ready", 15*time.Second)

	st := s.Status()
	if st.Shape == nil || st.Shape.MoeCacheMiB != 0 || st.Shape.NCpuMoe == 0 || st.Shape.NCpuMoe == 30 {
		t.Fatalf("older build should use static partial --n-cpu-moe with no cache, got %+v", st.Shape)
	}
	if strings.Contains(e.Starts()[0], "--moe-cache-mib") {
		t.Fatalf("older build must not receive --moe-cache-mib: %v", e.Starts())
	}
}
