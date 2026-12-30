//go:build !windows

package run

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/settings"
)

func TestTuneCombinedPrefillDecodeScoringAndLongProbes(t *testing.T) {
	// Verify buildTuneProbes(4096) pads each probe realistically (~16 KiB per prompt).
	longProbes := buildTuneProbes(4096)
	if len(longProbes) != len(TuneProbes) {
		t.Fatalf("got %d probes, want %d", len(longProbes), len(TuneProbes))
	}
	for i, p := range longProbes {
		if len(p) < 16000 || !strings.Contains(p, TuneProbes[i]) {
			t.Fatalf("long probe %d too short or missing base prompt (len=%d)", i, len(p))
		}
	}

	// Verify combined prefill+decode scoring prefers a challenger that doubles prefill AND lifts
	// decode (+17%) over one with a tiny extra decode gain (+18%) but zero prefill speedup.
	share75 := 0.75
	key := TuneKey{TopoFingerprint: "topo-sprinter", BackendTag: "cuda@b13171", ModelKey: "qwen4.gguf"}
	cands := []TuneCandidate{
		{Name: "stock", Runner: RunnerLlama, UBatch: 512},
		{Name: "decode-only", Runner: RunnerLlama, UBatch: 1024},
		{Name: "moeshare-75", Runner: RunnerLlama, UBatch: 512, MoECacheMiB: 7424, MoECacheCPUShare: &share75},
	}
	runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
		switch c.Name {
		case "stock":
			return makeSamples(seed, "exact", [3]float64{1000, 1000, 1000}, [3]float64{1000, 1000, 1000}), nil
		case "decode-only":
			// +18% decode (820ms), 0% prefill (1000ms) -> wall 1820ms (-9%)
			return makeSamples(seed, "exact", [3]float64{1000, 1000, 1000}, [3]float64{820, 820, 820}), nil
		case "moeshare-75":
			// 2x prefill (500ms) + 17% faster decode (830ms) -> wall 1330ms (-33.5%!)
			return makeSamples(seed, "exact", [3]float64{500, 500, 500}, [3]float64{830, 830, 830}), nil
		default:
			return nil, nil
		}
	})
	rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
	if err != nil {
		t.Fatalf("RunTuneTournament: %v", err)
	}
	if rep.Winner != "moeshare-75" {
		t.Fatalf("winner = %q, want moeshare-75 (reason: %s)", rep.Winner, rep.Reason)
	}
	if rep.Entry.PrefillSpeedupPct < 45 || rep.Entry.WallSpeedupPct < 30 {
		t.Fatalf("expected strong prefill & wall speedups, got prefill=%.2f%% wall=%.2f%%", rep.Entry.PrefillSpeedupPct, rep.Entry.WallSpeedupPct)
	}
	if rep.Entry.MoECacheCPUShare == nil || *rep.Entry.MoECacheCPUShare != 0.75 {
		t.Fatalf("winner MoECacheCPUShare = %v, want 0.75", rep.Entry.MoECacheCPUShare)
	}
}

func TestGenerateAltTuneCandidatesTempestAndQwen4Safety(t *testing.T) {
	mainHelp := `
basalt serve MODEL.basalt [server args...]
  --max-context N              KV capacity
  --max-running N              max concurrent requests
  --gpu A,B,..|all             GPUs to use
  --kv fp16|int8|nvfp4|fp8     KV storage format
  --drafter NAME               block/MTP drafter: dmtp, dflash2, or mtp
  --kv-resident N|host|auto    KV streaming resident window
  --conversation-cache-disk-mib N  disk budget
`
	serveHelp := `
usage: basalt serve [--host HOST] [--port PORT] [--alias ALIAS] [--health-loading {200,503}]
  --host HOST
  --port PORT
  --alias ALIAS
  --health-loading {200,503}
`
	h := ParseAltHelp(mainHelp, serveHelp)
	dir := t.TempDir()

	writePack := func(name, arch string) string {
		meta := []byte(`{"arch":"` + arch + `","gguf_kv":{"general.architecture":"` + arch + `"}}`)
		var hdr [64]byte
		copy(hdr[:8], "BASALTMF")
		hdr[8] = 2
		hdr[12] = 1
		var ent [128]byte
		copy(ent[:4], "meta")
		ent[64] = 192
		ent[72] = byte(len(meta))
		ent[73] = byte(len(meta) >> 8)
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, append(append(hdr[:], ent[:]...), meta...), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}

	// 1. qwen4exp on 16 GB Blackwell basalt: stock picks --kv nvfp4; challengers test int8/fp16,
	// drafters (dmtp/dflash2/mtp), and numeric kv-resident 20480 (at 32k ctx) — NEVER kv-resident auto!
	qwenPack := writePack("qwen4.basalt", "qwen4exp")
	cQwen := GenerateAltTuneCandidates(RunnerBasalt, qwenPack, "127.0.0.1", fit.Shape{Slots: 1, CtxPerSlot: 32768}, 1, 16384, settings.Defaults().KVTier, dir, nil, h)
	var namesQwen []string
	for _, c := range cQwen {
		namesQwen = append(namesQwen, c.Name)
	}
	for _, want := range []string{"stock", "kv-int8", "kv-fp16", "drafter-dmtp", "drafter-dflash2", "drafter-mtp", "kvres-20480"} {
		if !slices.Contains(namesQwen, want) {
			t.Errorf("qwen4 basalt candidates missing %q: %v", want, namesQwen)
		}
	}
	if slices.Contains(namesQwen, "kvres-auto") {
		t.Fatalf("qwen4exp basalt must never generate kvres-auto: %v", namesQwen)
	}

	// 2. museglimmer on basalt DOES allow kv-resident auto and host.
	musePack := writePack("muse.basalt", "museglimmer")
	cMuse := GenerateAltTuneCandidates(RunnerBasalt, musePack, "127.0.0.1", fit.Shape{Slots: 1, CtxPerSlot: 32768}, 1, 16384, settings.Defaults().KVTier, dir, nil, h)
	var namesMuse []string
	for _, c := range cMuse {
		namesMuse = append(namesMuse, c.Name)
	}
	if !slices.Contains(namesMuse, "kvres-auto") || !slices.Contains(namesMuse, "kvres-host") {
		t.Fatalf("museglimmer should include kvres-auto and kvres-host, got %v", namesMuse)
	}

	// 3. Tempest on AMD RDNA 4 does NOT include Blackwell-only kv-nvfp4.
	cTemp := GenerateAltTuneCandidates(RunnerTempest, qwenPack, "127.0.0.1", fit.Shape{Slots: 1, CtxPerSlot: 16384}, 1, 16384, settings.Defaults().KVTier, dir, nil, h)
	for _, c := range cTemp {
		if c.Name == "kv-nvfp4" {
			t.Fatalf("tempest must not propose Blackwell-only kv-nvfp4: %+v", c)
		}
	}
}

// TestTuneLlamaRoundTripBookAndLaunchAutoApply verifies the full end-to-end autotuning cycle for
// llama-server: Tune -> tune.json + state.json calibration book -> automatic application on BOTH
// main-server launch args (applyMainLlamaTune) AND StartMind (real fakellama launch)!
func TestTuneLlamaRoundTripBookAndLaunchAutoApply(t *testing.T) {
	dir := t.TempDir()
	ctl := t.TempDir()
	binDir := filepath.Join(dir, "backends", "cuda-linux-x64@b13171")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fakeBin := filepath.Join(binDir, serverBinName())
	if out, err := exec.Command("go", "build", "-o", fakeBin, "../internal/fakellama").CombinedOutput(); err != nil {
		t.Fatalf("build fakellama: %v\n%s", err, out)
	}

	// Write a tiny valid model GGUF + DFlash2 drafter GGUF.
	modelPath := writeTestDFlash2GGUF(t, dir, "qwen4-35b-a3b.gguf")
	draftPath := writeTestDFlash2GGUF(t, dir, "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")

	rtx5080 := probe.GPU{
		Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080",
		ComputeCap: "12.0", VRAMTotalMiB: 16384, VRAMUsedMiB: 256,
		PeakBWGbps: 960, PCIeGen: 5, PCIeMaxGen: 5, PCIeWidth: 16, PCIeMaxWidth: 16,
	}
	hw := probe.Hardware{
		OS: "linux", Arch: "amd64", CPUName: "AMD Ryzen 9 9950X",
		Cores: 32, PhysicalCores: 16, AVX2: true, RAMTotalMiB: 65536, RAMAvailMiB: 56000, DiskFreeMiB: 500000,
		GPUs: []probe.GPU{rtx5080},
	}

	sup, err := New(Config{
		DataDir:     dir,
		Catalog:     &catalog.Catalog{Version: 10},
		NoAutoStart: true,
		ExtraEnv:    []string{"FAKELLAMA_CTL=" + ctl, "FAKELLAMA_SPEC_DRAFT=1"},
		ReadyQuiet:  100 * time.Millisecond,
		LoadTimeout: 15 * time.Second,
		Probe:       func(context.Context) (probe.Hardware, error) { return hw, nil },
		Sense: func(context.Context, []int, int) gpusense.Picture {
			return gpusense.Picture{Adapters: []gpusense.Adapter{{
				Index: 0, Vendor: "nvidia", VendorID: 0x10de, Name: rtx5080.Name,
				UUID: "GPU-5080-TUNE", DedicatedMiB: 16384, UsedMiB: 256, Source: "nvidia-smi",
			}}}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(sup.Shutdown)
	sup.mu.Lock()
	sup.st.Backend = "cuda-linux-x64"
	sup.st.Build = "b13171"
	sup.mu.Unlock()
	sup.save()

	// Seed full help for fakeBin so all knobs are advertised cleanly.
	fullHelp := ParseHelp(`
-m, --model FNAME                       model path
-ngl, --gpu-layers N                    gpu layers
-np, --parallel N                       slots
-c, --ctx-size N                        ctx size
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-t, --threads N                         cpu threads
-ctk, --cache-type-k TYPE               kv k
-ctv, --cache-type-v TYPE               kv v
--n-cpu-moe N                           cpu moe layers
--moe-cache-mib N                       moe cache mib
--moe-cache-cpu-share F                 moe cache cpu share
--layered-prefill, --no-layered-prefill layered prefill
--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,ngram-mod  spec type
--spec-draft-model, -md FNAME           draft model
--spec-draft-n-max N                    max draft tokens
--slot-save-path PATH                   slot save path
--fit on|off                            fit
--host HOST                             host
--port PORT                             port
-a, --alias NAME                        alias
`)
	helpCache.Store(fakeBin, fullHelp)
	t.Cleanup(func() { helpCache.Delete(fakeBin) })

	// 1. Run Supervisor.Tune with a deterministic mock runner where spec-draft-dflash2-n8 wins!
	rep, err := sup.Tune(context.Background(), TuneRequest{
		Path:         modelPath,
		DraftPath:    draftPath,
		SpecType:     "draft-dflash2",
		Cards:        []int{0},
		Slots:        1,
		CtxPerSlot:   8192,
		PromptTokens: 256,
		Runner: TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
			if c.Name == "spec-draft-dflash2-n8" {
				return makeSamples(seed, "exact", [3]float64{30, 30, 30}, [3]float64{600, 600, 600}), nil
			}
			return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
		}),
	})
	if err != nil {
		t.Fatalf("Supervisor.Tune llama: %v", err)
	}
	if rep.Winner != "spec-draft-dflash2-n8" || rep.Entry.SpecType != "draft-dflash2" || rep.Entry.SpecDraftNMax != 8 || rep.Entry.Runner != "llama" {
		t.Fatalf("unexpected tune report: winner=%s entry=%+v", rep.Winner, rep.Entry)
	}

	// Verify state.json calibration book recorded tuned prefill/decode speeds!
	sup.mu.Lock()
	bookCount := len(sup.st.Book.Entries)
	sup.mu.Unlock()
	if bookCount == 0 {
		t.Fatalf("expected Supervisor.Tune to record perf into state.json calibration book")
	}

	// 2. Verify ALL knobs (UBatch, Threads, LayeredPrefill, MoECacheMiB, MoECacheCPUShare, Spec*)
	// round-trip through TuneStore and auto-apply via applyMainLlamaTune (main server path!).
	share75 := 0.75
	lpTrue := true
	richEntry := rep.Entry
	richEntry.UBatch = 2048
	richEntry.Threads = 12
	richEntry.LayeredPrefill = &lpTrue
	richEntry.MoECacheMiB = 4096
	richEntry.MoECacheCPUShare = &share75
	if err := LoadTuneStore(dir).Record(richEntry); err != nil {
		t.Fatal(err)
	}
	reloaded, ok := LoadTuneStore(dir).Lookup(rep.Key)
	if !ok {
		t.Fatalf("Lookup(%s) failed after Record", rep.Key.String())
	}
	mainShape := fit.Shape{Slots: 1, CtxPerSlot: 8192, NCpuMoe: 41, KVType: "q8_0"}
	mainArgs := []string{"-m", modelPath, "-ngl", "999", "-np", "1", "-c", "8192", "--n-cpu-moe", "41", "-ub", "512", "--host", "127.0.0.1", "--port", "40001"}
	applied := applyMainLlamaTune(mainArgs, &mainShape, reloaded, fullHelp, 6000, nil)
	appliedStr := " " + strings.Join(applied, " ") + " "
	for _, want := range []string{
		" -ub 2048 ",
		" -t 12 ",
		" --layered-prefill ",
		" --moe-cache-mib 4096 ",
		" --moe-cache-cpu-share 0.75 ",
		" --spec-type draft-dflash2 ",
		" --spec-draft-model " + draftPath + " ",
		" --spec-draft-n-max 8 ",
	} {
		if !strings.Contains(appliedStr, want) {
			t.Errorf("applyMainLlamaTune missing %q in %q", want, appliedStr)
		}
	}

	// 3. Verify StartMind (minds.go path) automatically reads tune.json and launches fakellama
	// with the persisted tuned flags (-ub 2048, -t 12, --layered-prefill, --spec-type draft-dflash2)!
	m, err := sup.StartMind(context.Background(), MindAsk{
		Name:   "tuned-llama",
		FitAsk: FitAsk{Path: modelPath, Cards: []int{0}, Slots: 1, Ctx: 4096, KVType: "q8_0"},
	})
	if err != nil {
		t.Fatalf("StartMind tuned-llama: %v", err)
	}
	defer sup.StopMind("tuned-llama")
	if m.Phase != "ready" {
		t.Fatalf("tuned-llama phase = %q (why=%q)", m.Phase, m.Why)
	}
	startsRaw, err := os.ReadFile(filepath.Join(ctl, "starts.log"))
	if err != nil {
		t.Fatalf("read starts.log: %v", err)
	}
	startsLine := string(startsRaw)
	for _, want := range []string{"-ub 2048", "-t 12", "--layered-prefill", "--spec-type draft-dflash2", "--spec-draft-model " + draftPath, "--spec-draft-n-max 8"} {
		if !strings.Contains(startsLine, want) {
			t.Errorf("StartMind launch missing tuned flag %q:\n%s", want, startsLine)
		}
	}
}

// TestTuneAltBackendBasaltRoundTripBookAndLaunchAutoApply verifies the full end-to-end autotuning
// cycle for basalt using the real AltTuneRunner + fakealt binary:
//  1. Rejected --kv fp16 arm fails gracefully without aborting the tournament;
//  2. Winning --drafter dmtp (+ --kv nvfp4) persists into tune.json AND state.json book;
//  3. Subsequent StartMind automatically applies --kv nvfp4 and --drafter dmtp!
func TestTuneAltBackendBasaltRoundTripBookAndLaunchAutoApply(t *testing.T) {
	dir := t.TempDir()
	ctl := t.TempDir()
	fakeAltBin := filepath.Join(dir, "basalt")
	if out, err := exec.Command("go", "build", "-o", fakeAltBin, "../internal/fakealt").CombinedOutput(); err != nil {
		t.Fatalf("build fakealt: %v\n%s", err, out)
	}

	// Synthetic qwen4exp .basalt pack (16 MiB) so qwen4exp arch rules are exercised too!
	meta := []byte(`{"arch":"qwen4exp","gguf_kv":{"general.architecture":"qwen4exp"}}`)
	var hdr [64]byte
	copy(hdr[:8], "BASALTMF")
	hdr[8] = 2
	hdr[12] = 1
	var ent [128]byte
	copy(ent[:4], "meta")
	ent[64] = 192
	ent[72] = byte(len(meta))
	ent[73] = byte(len(meta) >> 8)
	packBytes := make([]byte, 16<<20)
	copy(packBytes[:64], hdr[:])
	copy(packBytes[64:192], ent[:])
	copy(packBytes[192:], meta)
	packPath := filepath.Join(dir, "Qwen4-35B-A3B-NVFP4.basalt")
	if err := os.WriteFile(packPath, packBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	rtx5080 := probe.GPU{
		Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 5080",
		ComputeCap: "12.0", VRAMTotalMiB: 16384, VRAMUsedMiB: 256,
		PeakBWGbps: 960, PCIeGen: 5, PCIeMaxGen: 5, PCIeWidth: 16, PCIeMaxWidth: 16,
	}
	hw := probe.Hardware{
		OS: "linux", Arch: "amd64", Cores: 16, PhysicalCores: 8, RAMTotalMiB: 65536, RAMAvailMiB: 50000, DiskFreeMiB: 500000,
		GPUs: []probe.GPU{rtx5080},
	}

	sup, err := New(Config{
		DataDir:     dir,
		Catalog:     &catalog.Catalog{Version: 10},
		NoAutoStart: true,
		ExtraEnv: []string{
			"FAKEALT_CTL=" + ctl,
			"FAKEALT_REJECT_ARGS=--kv fp16",
			"FAKEALT_FAST_ARG=--drafter dmtp",
		},
		ReadyQuiet:  100 * time.Millisecond,
		LoadTimeout: 15 * time.Second,
		Probe:       func(context.Context) (probe.Hardware, error) { return hw, nil },
		Sense: func(context.Context, []int, int) gpusense.Picture {
			return gpusense.Picture{Adapters: []gpusense.Adapter{{
				Index: 0, Vendor: "nvidia", VendorID: 0x10de, Name: rtx5080.Name,
				UUID: "GPU-5080-ALT", DedicatedMiB: 16384, UsedMiB: 256, Source: "nvidia-smi",
			}}}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(sup.Shutdown)

	// 1. Run end-to-end basalt tune via real AltTuneRunner + fakealt!
	rep, err := sup.Tune(context.Background(), TuneRequest{
		Path:       packPath,
		Backend:    "basalt",
		BackendBin: fakeAltBin,
		Cards:      []int{0},
		Slots:      1,
		CtxPerSlot: 16384,
		MaxTokens:  32,
	})
	if err != nil {
		t.Fatalf("Supervisor.Tune basalt: %v", err)
	}
	if rep.Winner != "drafter-dmtp" {
		t.Fatalf("basalt tune winner = %q, want drafter-dmtp (reason: %s, arms: %+v)", rep.Winner, rep.Reason, rep.Arms)
	}
	if rep.Entry.Runner != "basalt" || rep.Entry.AltKV != "nvfp4" || rep.Entry.AltDrafter != "dmtp" {
		t.Fatalf("unexpected basalt TuneEntry: %+v", rep.Entry)
	}
	// Verify --kv fp16 was gracefully recorded as an error arm without failing tune.
	foundRejected := false
	for _, arm := range rep.Arms {
		if arm.Name == "kv-fp16" && arm.Error != "" {
			foundRejected = true
		}
	}
	if !foundRejected {
		t.Fatalf("expected kv-fp16 rejection to be recorded gracefully in arms: %+v", rep.Arms)
	}

	// Verify state.json calibration book persisted basalt tuned speeds!
	sup.mu.Lock()
	bookLen := len(sup.st.Book.Entries)
	sup.mu.Unlock()
	if bookLen == 0 {
		t.Fatalf("expected basalt tune to persist perf into state.json calibration book")
	}

	// 2. Now launch a basalt mind with NO manual drafter flags: StartMind MUST read tune.json
	// and automatically launch fakealt with --kv nvfp4 AND --drafter dmtp!
	m, err := sup.StartMind(context.Background(), MindAsk{
		Name:       "tuned-basalt",
		Backend:    "basalt",
		BackendBin: fakeAltBin,
		FitAsk:     FitAsk{Path: packPath, Cards: []int{0}, Slots: 1, Ctx: 16384},
	})
	if err != nil {
		t.Fatalf("StartMind tuned-basalt: %v", err)
	}
	defer sup.StopMind("tuned-basalt")
	if m.Phase != "ready" || m.Backend != "basalt" {
		t.Fatalf("unexpected basalt mind: %+v", m)
	}
	rawLaunch, err := os.ReadFile(filepath.Join(ctl, "launch.json"))
	if err != nil {
		t.Fatalf("read launch.json: %v", err)
	}
	var launch struct {
		Args []string `json:"args"`
	}
	if err := json.Unmarshal(rawLaunch, &launch); err != nil {
		t.Fatal(err)
	}
	joined := " " + strings.Join(launch.Args, " ") + " "
	for _, want := range []string{" --kv nvfp4 ", " --drafter dmtp "} {
		if !strings.Contains(joined, want) {
			t.Errorf("StartMind basalt missing auto-applied tuned flag %q in %q", want, joined)
		}
	}
	if strings.Contains(joined, "--kv-resident auto") {
		t.Errorf("qwen4exp basalt must never receive --kv-resident auto: %q", joined)
	}
}
