//go:build !windows

package run_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/run"
	"github.com/CharlesMod/easyEngine/settings"
)

func buildFakeAlt(t *testing.T, dir, name string) string {
	t.Helper()
	bin := filepath.Join(dir, name)
	cmd := exec.Command("go", "build", "-o", bin, "../internal/fakealt")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build fakealt: %v\n%s", err, out)
	}
	return bin
}

func TestSelectBackendCapabilityAndFeatureGating(t *testing.T) {
	dir := t.TempDir()
	basaltBin := filepath.Join(dir, "basalt")
	tempestBin := filepath.Join(dir, "tempest")
	_ = os.WriteFile(basaltBin, []byte("#!/bin/sh\n"), 0o755)
	_ = os.WriteFile(tempestBin, []byte("#!/bin/sh\n"), 0o755)
	packPath := filepath.Join(dir, "Qwen4-35B-A3B.basalt")
	_ = os.WriteFile(packPath, make([]byte, 1024), 0o644)
	ggufPath := filepath.Join(dir, "Qwen4-35B-A3B.gguf")
	_ = os.WriteFile(ggufPath, make([]byte, 1024), 0o644)

	cfg := settings.Backends{Preference: "auto", BasaltBin: basaltBin, TempestBin: tempestBin}
	rtx5080 := probe.GPU{Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0", VRAMTotalMiB: 16303}
	rtx4090 := probe.GPU{Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4090", ComputeCap: "8.9", VRAMTotalMiB: 24576}
	b200 := probe.GPU{Index: 0, Vendor: "nvidia", Name: "NVIDIA B200", ComputeCap: "10.0", VRAMTotalMiB: 180000}
	rx9070 := probe.GPU{Index: 0, Vendor: "amd", Name: "AMD Radeon RX 9070 XT", GFXArch: "gfx1201", VRAMTotalMiB: 16384}
	rx7900 := probe.GPU{Index: 0, Vendor: "amd", Name: "AMD Radeon RX 7900 XTX", GFXArch: "gfx1100", VRAMTotalMiB: 24576}
	rx6800 := probe.GPU{Index: 0, Vendor: "amd", Name: "AMD Radeon RX 6800 XT", GFXArch: "gfx1030", VRAMTotalMiB: 16384}
	strixHalo := probe.GPU{Index: 0, Vendor: "amd", Name: "AMD Radeon 8060S", GFXArch: "gfx1151", VRAMTotalMiB: 65536}
	rdna1 := probe.GPU{Index: 0, Vendor: "amd", Name: "AMD Radeon RX 5700 XT", GFXArch: "gfx1010", VRAMTotalMiB: 8192}
	mi250 := probe.GPU{Index: 0, Vendor: "amd", Name: "AMD Instinct MI250X", GFXArch: "gfx90a", VRAMTotalMiB: 65536}

	cases := []struct {
		name       string
		in         run.BackendGateInput
		wantKind   run.RunnerKind
		wantReason string
	}{
		{
			name:       "blackwell-sm120-basalt-auto",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rtx5080}, ModelPath: packPath},
			wantKind:   run.RunnerBasalt,
			wantReason: "selected basalt",
		},
		{
			name:       "rdna4-tempest-auto",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rx9070}, ModelPath: packPath},
			wantKind:   run.RunnerTempest,
			wantReason: "selected tempest",
		},
		{
			name:       "rdna3-tempest-auto",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rx7900}, ModelPath: packPath},
			wantKind:   run.RunnerTempest,
			wantReason: "selected tempest",
		},
		{
			name:       "rdna2-tempest-auto",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rx6800}, ModelPath: packPath},
			wantKind:   run.RunnerTempest,
			wantReason: "selected tempest",
		},
		{
			name:       "rdna35-strix-halo-tempest-auto",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{strixHalo}, ModelPath: packPath},
			wantKind:   run.RunnerTempest,
			wantReason: "selected tempest",
		},
		{
			name:       "ada-sm89-falls-back-to-llama",
			in:         run.BackendGateInput{Preference: "basalt", BackendsCfg: cfg, GPUs: []probe.GPU{rtx4090}, ModelPath: packPath},
			wantKind:   run.RunnerLlama,
			wantReason: "not NVIDIA Blackwell sm_120+",
		},
		{
			name:       "b200-sm100-not-sm120-falls-back",
			in:         run.BackendGateInput{Preference: "basalt", BackendsCfg: cfg, GPUs: []probe.GPU{b200}, ModelPath: packPath},
			wantKind:   run.RunnerLlama,
			wantReason: "not NVIDIA Blackwell sm_120+",
		},
		{
			name:       "rdna1-falls-back-to-llama",
			in:         run.BackendGateInput{Preference: "tempest", BackendsCfg: cfg, GPUs: []probe.GPU{rdna1}, ModelPath: packPath},
			wantKind:   run.RunnerLlama,
			wantReason: "not AMD RDNA 2-4",
		},
		{
			name:       "cdna-falls-back-to-llama",
			in:         run.BackendGateInput{Preference: "tempest", BackendsCfg: cfg, GPUs: []probe.GPU{mi250}, ModelPath: packPath},
			wantKind:   run.RunnerLlama,
			wantReason: "not AMD RDNA 2-4",
		},
		{
			name:       "gguf-model-falls-back-even-with-basalt-pref",
			in:         run.BackendGateInput{Preference: "basalt", BackendsCfg: cfg, GPUs: []probe.GPU{rtx5080}, ModelPath: ggufPath},
			wantKind:   run.RunnerLlama,
			wantReason: "not a .basalt pack",
		},
		{
			name:       "lora-adapter-forces-llama",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rtx5080}, ModelPath: packPath, Args: []string{"--lora", "adapter.gguf"}},
			wantKind:   run.RunnerLlama,
			wantReason: "--lora adapters require llama-server",
		},
		{
			name:       "slot-save-parking-forces-llama",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rtx5080}, ModelPath: packPath, RequireSlotKV: true},
			wantKind:   run.RunnerLlama,
			wantReason: "native slot-save parking",
		},
		{
			name:       "mmproj-forces-llama",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rtx5080}, ModelPath: packPath, Projector: "/models/mmproj.gguf"},
			wantKind:   run.RunnerLlama,
			wantReason: "--mmproj projector requires llama-server",
		},
		{
			name:       "spec-type-forces-llama",
			in:         run.BackendGateInput{BackendsCfg: cfg, GPUs: []probe.GPU{rtx5080}, ModelPath: packPath, Spec: []string{"draft-dflash2"}},
			wantKind:   run.RunnerLlama,
			wantReason: "--spec-type",
		},
		{
			name:       "missing-basalt-binary-falls-back",
			in:         run.BackendGateInput{BackendsCfg: settings.Backends{Preference: "auto"}, GPUs: []probe.GPU{rtx5080}, ModelPath: packPath},
			wantKind:   run.RunnerLlama,
			wantReason: "not configured or installed",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := run.SelectBackend(tc.in)
			if got.Kind != tc.wantKind {
				t.Fatalf("SelectBackend = %q (reason: %q), want %q", got.Kind, got.Reason, tc.wantKind)
			}
			if !strings.Contains(got.Reason, tc.wantReason) {
				t.Fatalf("Reason = %q, want substring %q", got.Reason, tc.wantReason)
			}
		})
	}
}

func writeSyntheticBasaltPack(t *testing.T, dir, name, arch string) string {
	t.Helper()
	meta := []byte(`{"arch":"` + arch + `","gguf_kv":{"general.architecture":"` + arch + `"}}`)
	var hdr [64]byte
	copy(hdr[:8], "BASALTMF")
	// version = 2, n_sections = 1
	hdr[8] = 2
	hdr[12] = 1
	var ent [128]byte
	copy(ent[:4], "meta")
	// offset = 64 + 128 = 192
	ent[64] = 192
	ent[72] = byte(len(meta))
	ent[73] = byte(len(meta) >> 8)
	buf := append(append(hdr[:], ent[:]...), meta...)
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestAltBackendBuildArgsAndKVTierFlags(t *testing.T) {
	mainHelp := `
basalt serve MODEL.basalt [server args...]
  --max-context N              KV capacity
  --max-running N              max concurrent requests
  --gpu A,B,..|all             GPUs to use
  --kv fp16|int8|nvfp4|fp8     KV storage format
  --kv-resident N|host|auto    KV streaming resident window
  --kv-disk auto|DIR           disk-backed KV tier
  --conversation-cache-disk-mib N  disk budget
  --conversation-cache-dir DIR     disk dir
  --conversation-cache-eviction NAME  lru or value
`
	serveHelp := `
usage: basalt serve [--host HOST] [--port PORT] [--alias ALIAS] [--health-loading {200,503}]
  --host HOST
  --port PORT
  --alias ALIAS
  --health-loading {200,503}
`
	h := run.ParseAltHelp(mainHelp, serveHelp)

	// 1. Default KVTier on 16 GB Blackwell: selects --kv nvfp4 and conversation disk cache,
	// and does NOT pass --kv-resident auto or --kv-disk unconditionally (real basalt v0.12.0
	// rejects --kv-resident auto on qwen4exp).
	kvDefault := settings.Defaults().KVTier
	argsDef, _ := run.BuildAltBackendArgs(run.RunnerBasalt, "/models/qwen4.basalt", "127.0.0.1", 49123, "qwen4", fit.Shape{Slots: 2, CtxPerSlot: 65536}, 1, 16384, kvDefault, "/data/kv-tier/qwen4", nil, h)
	lineDef := " " + strings.Join(argsDef, " ") + " "
	for _, want := range []string{
		" serve /models/qwen4.basalt ",
		" --host 127.0.0.1 ",
		" --port 49123 ",
		" --alias qwen4 ",
		" --max-context 65536 ",
		" --max-running 2 ",
		" --gpu 0 ",
		" --health-loading 503 ",
		" --kv nvfp4 ",
		" --conversation-cache-disk-mib 4096 ",
		" --conversation-cache-dir /data/kv-tier/qwen4/conversations ",
		" --conversation-cache-eviction lru ",
	} {
		if !strings.Contains(lineDef, want) {
			t.Errorf("missing %q in default basalt args: %q", want, lineDef)
		}
	}
	if strings.Contains(lineDef, "--kv-resident") || strings.Contains(lineDef, "--kv-disk") {
		t.Errorf("default KVTier must not pass --kv-resident or --kv-disk unconditionally: %q", lineDef)
	}

	// 2. Explicitly configured kv_tier.resident=auto + kv_tier.disk=auto on a backend supporting auto.
	kvExplicitAuto := kvDefault
	kvExplicitAuto.Resident = "auto"
	kvExplicitAuto.Disk = "auto"
	argsAuto, _ := run.BuildAltBackendArgs(run.RunnerBasalt, "/models/muse.basalt", "127.0.0.1", 49123, "muse", fit.Shape{Slots: 1, CtxPerSlot: 32768}, 1, 16384, kvExplicitAuto, "/data/kv-tier/muse", nil, h)
	lineAuto := " " + strings.Join(argsAuto, " ") + " "
	for _, want := range []string{" --kv int8 ", " --kv-resident auto ", " --kv-disk auto "} {
		if !strings.Contains(lineAuto, want) {
			t.Errorf("missing %q in explicit auto kv-tier args: %q", want, lineAuto)
		}
	}

	// 3. Real qwen4exp .basalt header with kv_tier.resident=auto skips --kv-resident auto with a note!
	qwen4Pack := writeSyntheticBasaltPack(t, t.TempDir(), "qwen4.basalt", "qwen4exp")
	kvQwenAuto := kvDefault
	kvQwenAuto.Resident = "auto"
	argsQwen, notesQwen := run.BuildAltBackendArgs(run.RunnerBasalt, qwen4Pack, "127.0.0.1", 49123, "qwen4", fit.Shape{Slots: 1, CtxPerSlot: 65536}, 1, 16384, kvQwenAuto, "/data/kv-tier/qwen4", nil, h)
	if strings.Contains(strings.Join(argsQwen, " "), "--kv-resident") || len(notesQwen) == 0 {
		t.Fatalf("qwen4exp must skip --kv-resident auto with note: args=%v notes=%v", argsQwen, notesQwen)
	}

	// 4. Real basalt v0.12.0 strict --kv-disk DIR (requires explicit numeric --kv-resident N):
	// when resident="" or "auto", skips --kv-disk cleanly with a note; when resident="20480" & slots=1,
	// selects --kv int8 (not nvfp4) and emits --kv-resident 20480 --kv-disk <dir>.
	strictMain := strings.ReplaceAll(mainHelp, "--kv-disk auto|DIR           disk-backed KV tier",
		"--kv-disk DIR                disk-backed KV streaming (requires --kv int8 or --kv fp16, explicit --kv-resident N)")
	hStrict := run.ParseAltHelp(strictMain, serveHelp)
	kvDiskAuto := kvDefault
	kvDiskAuto.Disk = "auto"
	argsStrictAuto, notesStrict := run.BuildAltBackendArgs(run.RunnerBasalt, "/models/qwen4.basalt", "127.0.0.1", 49123, "qwen4", fit.Shape{Slots: 1, CtxPerSlot: 32768}, 1, 16384, kvDiskAuto, "/data/kv-tier/qwen4", nil, hStrict)
	if strings.Contains(strings.Join(argsStrictAuto, " "), "--kv-disk") || len(notesStrict) == 0 {
		t.Fatalf("strict --kv-disk without numeric resident should skip --kv-disk with note: args=%v notes=%v", argsStrictAuto, notesStrict)
	}
	kvNum := kvDiskAuto
	kvNum.Resident = "20480"
	argsStrictNum, _ := run.BuildAltBackendArgs(run.RunnerBasalt, "/models/qwen4.basalt", "127.0.0.1", 49123, "qwen4", fit.Shape{Slots: 1, CtxPerSlot: 32768}, 1, 16384, kvNum, "/data/kv-tier/qwen4", nil, hStrict)
	lineNum := strings.Join(argsStrictNum, " ")
	if !strings.Contains(lineNum, "--kv int8") || !strings.Contains(lineNum, "--kv-resident 20480") || !strings.Contains(lineNum, "--kv-disk /data/kv-tier/qwen4/kv-disk") {
		t.Fatalf("strict --kv-disk with numeric resident should pass --kv int8 + --kv-resident 20480 + --kv-disk: %v", argsStrictNum)
	}

	// 5. kv_tier.mode = "off" emits none of the KV tier flags.
	kvOff := kvExplicitAuto
	kvOff.Mode = "off"
	argsOff, _ := run.BuildAltBackendArgs(run.RunnerBasalt, "/models/qwen4.basalt", "127.0.0.1", 49123, "qwen4", fit.Shape{Slots: 1, CtxPerSlot: 8192}, 1, 16384, kvOff, "/data/kv-tier/qwen4", nil, h)
	lineOff := strings.Join(argsOff, " ")
	if strings.Contains(lineOff, "--kv-resident") || strings.Contains(lineOff, "--kv-disk") || strings.Contains(lineOff, "--conversation-cache-disk-mib") {
		t.Fatalf("kv_tier off must not emit KV tier flags: %q", lineOff)
	}
}

func TestAltBackendBasaltAndTempestMindLifecycleAndProxy(t *testing.T) {
	t.Run("basalt-blackwell-with-cuda13-ld-library-path", func(t *testing.T) {
		dir := t.TempDir()
		ctl := t.TempDir()
		bin := buildFakeAlt(t, dir, "basalt")
		pack := filepath.Join(dir, "qwen4.basalt")
		if err := os.WriteFile(pack, make([]byte, 16<<20), 0o644); err != nil {
			t.Fatal(err)
		}
		// Seed a fake CUDA 13 backend directory with a Linux SONAME file symlink
		// (libcublasLt.so.13 -> libcublasLt.so.13.1.1.3) to verify LD_LIBRARY_PATH injection!
		cuda13Dir := filepath.Join(dir, "backends", "cuda13-linux-x64@b13171")
		if err := os.MkdirAll(cuda13Dir, 0o755); err != nil {
			t.Fatal(err)
		}
		realLib := filepath.Join(cuda13Dir, "libcublasLt.so.13.1.1.3")
		if err := os.WriteFile(realLib, []byte("fake"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("libcublasLt.so.13.1.1.3", filepath.Join(cuda13Dir, "libcublasLt.so.13")); err != nil {
			// Fallback on environments without symlink support
			if err := os.WriteFile(filepath.Join(cuda13Dir, "libcublasLt.so.13"), []byte("fake"), 0o644); err != nil {
				t.Fatal(err)
			}
		}

		// Configure settings.json with basalt_bin.
		sf := settings.Defaults()
		sf.Backends.Preference = "auto"
		sf.Backends.BasaltBin = bin
		if err := settings.Write(settings.Path(dir), sf); err != nil {
			t.Fatal(err)
		}

		sup, err := run.New(run.Config{
			DataDir:     dir,
			Catalog:     &catalog.Catalog{Version: 10},
			NoAutoStart: true,
			ExtraEnv:    []string{"FAKEALT_CTL=" + ctl, "FAKEALT_LOADING_ONCE=1"},
			ReadyQuiet:  100 * time.Millisecond,
			LoadTimeout: 10 * time.Second,
			Probe: func(context.Context) (probe.Hardware, error) {
				return probe.Hardware{
					OS: "linux", Arch: "amd64", RAMTotalMiB: 65536, RAMAvailMiB: 50000, DiskFreeMiB: 500000,
					GPUs: []probe.GPU{{Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080", ComputeCap: "12.0", VRAMTotalMiB: 16303, VRAMUsedMiB: 512}},
				}, nil
			},
			Sense: func(context.Context, []int, int) gpusense.Picture {
				return gpusense.Picture{Adapters: []gpusense.Adapter{{
					Index: 0, Vendor: "nvidia", VendorID: 0x10de, Name: "NVIDIA GeForce RTX 5080",
					UUID: "GPU-5080-TEST", DedicatedMiB: 16303, UsedMiB: 512, Source: "nvidia-smi",
				}}}
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(sup.Shutdown)

		m, err := sup.StartMind(context.Background(), run.MindAsk{
			Name:   "qwen4",
			FitAsk: run.FitAsk{Path: pack, Cards: []int{0}, Slots: 1, Ctx: 16384},
		})
		if err != nil {
			t.Fatalf("StartMind basalt: %v", err)
		}
		if m.Phase != "ready" || m.Backend != "basalt" || !strings.Contains(m.BackendReason, "selected basalt") {
			t.Fatalf("unexpected basalt mind: %+v", m)
		}

		// Verify launch args, CUDA_VISIBLE_DEVICES, --kv-resident auto, --kv-disk auto, and CUDA 13 LD_LIBRARY_PATH!
		var launch struct {
			Args               []string `json:"args"`
			LDLibraryPath      string   `json:"ld_library_path"`
			CUDAVisibleDevices string   `json:"cuda_visible_devices"`
		}
		rawLaunch, err := os.ReadFile(filepath.Join(ctl, "launch.json"))
		if err != nil {
			t.Fatalf("read launch.json: %v", err)
		}
		if err := json.Unmarshal(rawLaunch, &launch); err != nil {
			t.Fatal(err)
		}
		joined := strings.Join(launch.Args, " ")
		if !strings.Contains(joined, "serve "+pack) || !strings.Contains(joined, "--kv nvfp4") || !strings.Contains(joined, "--conversation-cache-disk-mib 4096") {
			t.Fatalf("unexpected basalt args: %q", joined)
		}
		if strings.Contains(joined, "--kv-resident auto") {
			t.Fatalf("default basalt launch must not pass --kv-resident auto unconditionally: %q", joined)
		}
		if launch.CUDAVisibleDevices != "GPU-5080-TEST" {
			t.Fatalf("CUDA_VISIBLE_DEVICES = %q, want GPU-5080-TEST", launch.CUDAVisibleDevices)
		}
		if !strings.Contains(launch.LDLibraryPath, cuda13Dir) {
			t.Fatalf("LD_LIBRARY_PATH %q missing CUDA 13 dir %q", launch.LDLibraryPath, cuda13Dir)
		}

		// Exercise OpenAI proxy routing via api.API (/minds/qwen4/v1/chat/completions).
		a := &api.API{S: sup}
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1/minds/qwen4/v1/chat/completions", bytes.NewBufferString(`{"model":"qwen4","messages":[{"role":"user","content":"ping"}]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		a.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "alt-ok:qwen4:ping") {
			t.Fatalf("proxy response: code=%d body=%s", rec.Code, rec.Body.String())
		}

		// Graceful shutdown.
		if err := sup.StopMind("qwen4"); err != nil {
			t.Fatalf("StopMind basalt: %v", err)
		}
		if _, ok := sup.MindURL("qwen4"); ok {
			t.Fatal("basalt mind still reachable after StopMind")
		}
	})

	t.Run("tempest-amd-rdna4-lifecycle", func(t *testing.T) {
		dir := t.TempDir()
		ctl := t.TempDir()
		bin := buildFakeAlt(t, dir, "tempest")
		pack := filepath.Join(dir, "qwen4.basalt")
		if err := os.WriteFile(pack, make([]byte, 16<<20), 0o644); err != nil {
			t.Fatal(err)
		}

		sup, err := run.New(run.Config{
			DataDir:     dir,
			Catalog:     &catalog.Catalog{Version: 10},
			NoAutoStart: true,
			ExtraEnv:    []string{"FAKEALT_CTL=" + ctl},
			ReadyQuiet:  100 * time.Millisecond,
			LoadTimeout: 10 * time.Second,
			Probe: func(context.Context) (probe.Hardware, error) {
				return probe.Hardware{
					OS: "linux", Arch: "amd64", RAMTotalMiB: 65536, RAMAvailMiB: 50000, DiskFreeMiB: 500000,
					GPUs: []probe.GPU{{Index: 0, Vendor: "amd", Name: "AMD Radeon RX 9070 XT", GFXArch: "gfx1201", VRAMTotalMiB: 16384, VRAMUsedMiB: 256}},
				}, nil
			},
			Sense: func(context.Context, []int, int) gpusense.Picture {
				return gpusense.Picture{Adapters: []gpusense.Adapter{{
					Index: 0, Vendor: "amd", VendorID: 0x1002, Name: "AMD Radeon RX 9070 XT",
					DedicatedMiB: 16384, UsedMiB: 256, Source: "sysfs",
				}}}
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(sup.Shutdown)

		m, err := sup.StartMind(context.Background(), run.MindAsk{
			Name:       "rdna4-mind",
			Backend:    "tempest",
			BackendBin: bin,
			FitAsk:     run.FitAsk{Path: pack, Cards: []int{0}, Slots: 1, Ctx: 16384},
		})
		if err != nil {
			t.Fatalf("StartMind tempest: %v", err)
		}
		if m.Phase != "ready" || m.Backend != "tempest" || !strings.Contains(m.BackendReason, "selected tempest") {
			t.Fatalf("unexpected tempest mind: %+v", m)
		}
		var launch struct {
			HIPVisible  string `json:"hip_visible_devices"`
			ROCRVisible string `json:"rocr_visible_devices"`
		}
		rawLaunch, err := os.ReadFile(filepath.Join(ctl, "launch.json"))
		if err != nil {
			t.Fatal(err)
		}
		_ = json.Unmarshal(rawLaunch, &launch)
		if launch.HIPVisible != "0" || launch.ROCRVisible != "0" {
			t.Fatalf("expected HIP/ROCR_VISIBLE_DEVICES=0, got %+v", launch)
		}
		if err := sup.StopMind("rdna4-mind"); err != nil {
			t.Fatalf("StopMind tempest: %v", err)
		}
	})
}
