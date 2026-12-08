//go:build !windows

package run_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/run"
)

func TestMindPerfPersistsAcrossStopAndRestart(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.InstallFake()
	if err := os.WriteFile(filepath.Join(e.Data, "state.json"), []byte(`{"mode":"local","backend":"fake","kv_type":"q4_0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(e.Ctl, "mine.gguf")
	testkit.WriteGGUF(t, e.Ctl, "mine.gguf", true)

	makeCfg := func() run.Config {
		cfg := e.Config()
		cfg.NoAutoStart = true
		cfg.StartSleeping = true
		cfg.Sense = func(ctx context.Context, ours []int, host int) gpusense.Picture {
			return gpusense.Picture{
				Adapters: []gpusense.Adapter{{Index: 0, Vendor: "nvidia", VendorID: 0x10de, Name: "RTX 5080", UUID: "GPU-fake-0", DedicatedMiB: 16303}},
				Sources:  map[string]string{"fake": "ok"},
			}
		}
		cfg.Others = func(context.Context, probe.GPU, []int) (int, error) { return 0, nil }
		return cfg
	}

	s := e.StartSup(makeCfg())
	ask := run.MindAsk{Name: "bonfire"}
	ask.Path = modelPath
	ask.Ctx, ask.Slots, ask.Cards = 4096, 1, []int{0}
	s.Register(ask)
	m, err := s.StartMind(context.Background(), ask)
	if err != nil {
		t.Fatalf("StartMind: %v", err)
	}
	if m.WakeSeconds <= 0 {
		t.Fatalf("expected positive WakeSeconds after StartMind, got %+v", m)
	}

	s.RecordMindPerf("bonfire", 1320.5, 58.2)

	findMind := func(sup *run.Supervisor, name string) run.Mind {
		for _, mm := range sup.Minds() {
			if mm.Name == name {
				return mm
			}
		}
		t.Fatalf("mind %q not found", name)
		return run.Mind{}
	}

	got := findMind(s, "bonfire")
	if got.PrefillTokPerS != 1320.5 || got.DecodeTokPerS != 58.2 || got.WakeSeconds <= 0 {
		t.Fatalf("ready mind missing perf stats: %+v", got)
	}

	// Stopped mind must still advertise its persisted speed and wake stats.
	if err := s.StopMind("bonfire"); err != nil {
		t.Fatalf("StopMind: %v", err)
	}
	stopped := findMind(s, "bonfire")
	if stopped.Phase != "stopped" || stopped.PrefillTokPerS != 1320.5 || stopped.DecodeTokPerS != 58.2 || stopped.WakeSeconds <= 0 {
		t.Fatalf("stopped mind lost perf stats: %+v", stopped)
	}
	s.Stop()

	// Fresh Supervisor loaded from state.json still remembers persisted speed and wake stats.
	s2 := e.StartSup(makeCfg())
	s2.Register(ask)
	// Trigger picture capture once so s2 knows adapter 0's name, or start/list:
	if _, err := s2.StartMind(context.Background(), ask); err != nil {
		t.Fatalf("s2 StartMind: %v", err)
	}
	reloaded := findMind(s2, "bonfire")
	if reloaded.PrefillTokPerS != 1320.5 || reloaded.DecodeTokPerS != 58.2 || reloaded.WakeSeconds <= 0 {
		t.Fatalf("reloaded supervisor lost persisted perf stats: %+v", reloaded)
	}
}
