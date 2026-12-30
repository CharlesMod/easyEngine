package run

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/probe"
)

func fakeDigest(tag string) string {
	s := sha256.Sum256([]byte(tag))
	return hex.EncodeToString(s[:])
}

func makeSamples(seed int, digestSalt string, prefillMs, decodeMs [3]float64) []TuneSample {
	out := make([]TuneSample, 3)
	for i := 0; i < 3; i++ {
		out[i] = TuneSample{
			Task:            i,
			Digest:          fakeDigest(fmt.Sprintf("s%d-t%d-%s", seed, i, digestSalt)),
			PromptTokens:    100,
			PredictedTokens: 128,
			PrefillMs:       prefillMs[i],
			DecodeMs:        decodeMs[i],
		}
	}
	return out
}

func TestTuneTournamentOrderReversalAndWin(t *testing.T) {
	key := TuneKey{TopoFingerprint: "topo1", BackendTag: "cuda@b13171", ModelKey: "m.gguf"}
	cands := []TuneCandidate{
		{Name: "stock", UBatch: 512},
		{Name: "ubatch-1024", UBatch: 1024},
		{Name: "ubatch-2048", UBatch: 2048},
	}
	runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
		switch c.Name {
		case "stock":
			return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
		case "ubatch-1024":
			return makeSamples(seed, "exact", [3]float64{48, 48, 48}, [3]float64{950, 950, 950}), nil
		case "ubatch-2048":
			// 10% faster decode, non-regressing prefill, identical SHA-256 outputs on both seeds.
			return makeSamples(seed, "exact", [3]float64{45, 45, 45}, [3]float64{900, 900, 900}), nil
		default:
			return nil, fmt.Errorf("unexpected candidate %s", c.Name)
		}
	})

	rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
	if err != nil {
		t.Fatalf("RunTuneTournament: %v", err)
	}
	if rep.Winner != "ubatch-2048" {
		t.Fatalf("winner = %q, want ubatch-2048 (reason: %s)", rep.Winner, rep.Reason)
	}
	if rep.SpeedupPct != 10.0 {
		t.Fatalf("speedup = %.2f%%, want 10.00%%", rep.SpeedupPct)
	}
	// Verify Pass 1 is A/B (stock first) and Pass 2 is B/A (fastest challenger first, stock second).
	wantP1 := []string{"stock", "ubatch-1024", "ubatch-2048"}
	wantP2 := []string{"ubatch-2048", "stock"}
	if !slices.Equal(rep.OrderPass1, wantP1) {
		t.Fatalf("pass1 order = %v, want %v", rep.OrderPass1, wantP1)
	}
	if !slices.Equal(rep.OrderPass2, wantP2) {
		t.Fatalf("pass2 order = %v, want %v", rep.OrderPass2, wantP2)
	}
	if rep.Entry.UBatch != 2048 || rep.Entry.Winner != "ubatch-2048" || len(rep.Entry.ProbeDigest) != 16 {
		t.Fatalf("unexpected entry: %+v", rep.Entry)
	}
}

func TestTuneTournamentGates(t *testing.T) {
	key := TuneKey{TopoFingerprint: "topo1", BackendTag: "cuda@b13171", ModelKey: "m.gguf"}
	cands := []TuneCandidate{
		{Name: "stock", UBatch: 512},
		{Name: "challenger", UBatch: 2048},
	}

	t.Run("rejects-digest-mismatch", func(t *testing.T) {
		runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
			if c.Name == "stock" {
				return makeSamples(seed, "stock-out", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
			}
			// 25% faster but different token digest -> must reject immediately in Pass 1!
			return makeSamples(seed, "drifted-out", [3]float64{50, 50, 50}, [3]float64{750, 750, 750}), nil
		})
		rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Winner != "stock" || len(rep.OrderPass2) != 0 {
			t.Fatalf("digest mismatch should reject in pass 1: winner=%s p2=%v", rep.Winner, rep.OrderPass2)
		}
	})

	t.Run("rejects-prefill-wall-time-regression", func(t *testing.T) {
		runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
			if c.Name == "stock" {
				return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
			}
			// Decode is 5% faster (-150 ms total), but prefill is +300 ms slower -> joint wall time regresses!
			return makeSamples(seed, "exact", [3]float64{150, 150, 150}, [3]float64{950, 950, 950}), nil
		})
		rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Winner != "stock" {
			t.Fatalf("prefill regression should keep stock, got winner=%s (%s)", rep.Winner, rep.Reason)
		}
	})

	t.Run("rejects-single-workload-regression", func(t *testing.T) {
		runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
			if c.Name == "stock" {
				return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
			}
			// Pooled decode is faster (2850 vs 3000 = +5%), but task 2 regressed (1050 > 1000)!
			return makeSamples(seed, "exact", [3]float64{40, 40, 40}, [3]float64{900, 900, 1050}), nil
		})
		rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Winner != "stock" {
			t.Fatalf("single-workload regression should keep stock, got winner=%s (%s)", rep.Winner, rep.Reason)
		}
	})

	t.Run("rejects-below-2pct-threshold", func(t *testing.T) {
		runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
			if c.Name == "stock" {
				return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
			}
			// Only 1.2% faster -> below 2.0% noise floor!
			return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{988, 988, 988}), nil
		})
		rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Winner != "stock" {
			t.Fatalf("sub-threshold 1.2%% gain should keep stock, got winner=%s (%s)", rep.Winner, rep.Reason)
		}
	})

	t.Run("rejects-pass2-thermal-reversal", func(t *testing.T) {
		runner := TuneRunnerFunc(func(_ context.Context, c TuneCandidate, seed int) ([]TuneSample, error) {
			if c.Name == "stock" {
				return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1000, 1000, 1000}), nil
			}
			if seed == tuneSeedPass1 {
				// Won on seed 42 when running second,
				return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{900, 900, 900}), nil
			}
			// Lost on seed 73 when running first!
			return makeSamples(seed, "exact", [3]float64{50, 50, 50}, [3]float64{1020, 1020, 1020}), nil
		})
		rep, err := RunTuneTournament(context.Background(), key, cands, runner, 2.0, nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Winner != "stock" {
			t.Fatalf("pass 2 reversal should keep stock, got winner=%s (%s)", rep.Winner, rep.Reason)
		}
	})
}

func TestTuneStoreLoadFailedLatch(t *testing.T) {
	dir := t.TempDir()
	st := LoadTuneStore(dir)
	key := TuneKey{TopoFingerprint: "abc", BackendTag: "cuda@b13171", ModelKey: "m.gguf"}
	if err := st.Record(TuneEntry{Key: key, Winner: "ubatch-2048", UBatch: 2048, DecodeTokS: 80}); err != nil {
		t.Fatal(err)
	}
	if _, ok := st.Lookup(key); !ok {
		t.Fatal("expected recorded entry to be active")
	}
	if err := st.MarkLoadFailed(key); err != nil {
		t.Fatal(err)
	}
	// Reload from disk: Lookup must refuse latched entry, while All still reports it.
	reloaded := LoadTuneStore(dir)
	if _, ok := reloaded.Lookup(key); ok {
		t.Fatal("latched LoadFailed entry must not be returned by Lookup")
	}
	all := reloaded.All()
	if len(all) != 1 || !all[0].LoadFailed {
		t.Fatalf("expected 1 LoadFailed entry in All(), got %+v", all)
	}
	if err := reloaded.Reset(); err != nil {
		t.Fatal(err)
	}
	if len(LoadTuneStore(dir).All()) != 0 {
		t.Fatal("Reset should clear tune.json")
	}
}

func TestGenerateTuneCandidates(t *testing.T) {
	h := ParseHelp(`
-m, --model FNAME                       model path
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-sm, --split-mode {none,layer,row,tensor} split mode
--layered-prefill, --no-layered-prefill layered prefill
--moe-cache-mib N                       moe cache
`)
	baseArgs := []string{"-m", "m.gguf", "-b", "4096", "-ub", "512", "--layered-prefill", "--split-mode", "layer", "--tensor-split", "0.500,0.500", "--main-gpu", "0"}

	// Dual PCIe GPUs (no NVLink): must NOT generate p2p challenger, MUST generate ubatch/split/layered-prefill.
	pcieGPUs := []probe.GPU{
		{Index: 0, Vendor: "nvidia", Name: "Tesla P100"},
		{Index: 1, Vendor: "nvidia", Name: "Tesla P100"},
	}
	candsPCIe := GenerateTuneCandidates(baseArgs, []string{"GGML_CUDA_GRAPH_OPT=1"}, pcieGPUs, fit.Shape{}, h, 4096)
	namesPCIe := make([]string, len(candsPCIe))
	for i, c := range candsPCIe {
		namesPCIe[i] = c.Name
	}
	for _, want := range []string{"stock", "ubatch-1024", "ubatch-2048", "split-tensor", "no-layered-prefill"} {
		if !slices.Contains(namesPCIe, want) {
			t.Errorf("PCIe candidates missing %q: %v", want, namesPCIe)
		}
	}
	for _, n := range namesPCIe {
		if strings.HasPrefix(n, "p2p-") {
			t.Errorf("PCIe candidates must never include %q", n)
		}
	}

	// Dual NVLink GPUs: includes p2p challenger!
	nvlGPUs := []probe.GPU{
		{Index: 0, Vendor: "nvidia", Name: "NVIDIA H100", NVLinkPeers: []int{1}},
		{Index: 1, Vendor: "nvidia", Name: "NVIDIA H100", NVLinkPeers: []int{0}},
	}
	candsNVL := GenerateTuneCandidates(baseArgs, []string{"GGML_CUDA_P2P=1"}, nvlGPUs, fit.Shape{}, h, 4096)
	foundP2P := false
	for _, c := range candsNVL {
		if c.Name == "p2p-off" {
			foundP2P = true
		}
	}
	if !foundP2P {
		t.Fatalf("NVLink candidates should include p2p-off toggle")
	}

	// Partial MoE offload generates moe-cache challengers.
	moeArgs := []string{"-m", "m.gguf", "-b", "4096", "-ub", "512", "--n-cpu-moe", "12", "--moe-cache-mib", "512"}
	candsMoE := GenerateTuneCandidates(moeArgs, nil, pcieGPUs[:1], fit.Shape{NCpuMoe: 12}, h, 2400)
	hasOff := false
	for _, c := range candsMoE {
		if c.Name == "moecache-off" && c.MoECacheMiB == -1 {
			hasOff = true
		}
	}
	if !hasOff {
		t.Fatalf("MoE offload candidates should include moecache-off: %+v", candsMoE)
	}
}

func TestGenerateTuneCandidatesWithMoEShareAndSpeculation(t *testing.T) {
	dir := t.TempDir()
	draftPath := writeTestDFlash2GGUF(t, dir, "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")

	hFull := ParseHelp(`
-m, --model FNAME                       model path
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-t, --threads N                         cpu threads
--n-cpu-moe N                           cpu moe layers
--moe-cache-mib N                       moe cache mib
--moe-cache-cpu-share F                 moe cache cpu share
--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,ngram-mod  spec type
--spec-draft-model, -md FNAME           draft model
--spec-draft-n-max N                    max draft tokens
`)
	hOld := ParseHelp(`
-m, --model FNAME                       model path
-b, --batch-size N                      batch size
-ub, --ubatch-size N                    ubatch size
-t, --threads N                         cpu threads
--n-cpu-moe N                           cpu moe layers
--moe-cache-mib N                       moe cache mib
--spec-type none,ngram-mod              spec type
`)

	hw := probe.Hardware{Arch: "amd64", CPUName: "AMD Ryzen 7 9800X3D", Cores: 16, PhysicalCores: 8, AVX2: true, RAMTotalMiB: 65536}
	gpu := probe.GPU{Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 4060", PeakBWGbps: 272, PCIeGen: 4, PCIeMaxGen: 4, PCIeWidth: 8, PCIeMaxWidth: 8}
	baseArgs := []string{"-m", "qwen4.gguf", "-b", "4096", "-ub", "512", "--n-cpu-moe", "40", "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.50"}

	cands := GenerateTuneCandidatesWith(baseArgs, nil, []probe.GPU{gpu}, fit.Shape{NCpuMoe: 40, MoeCacheMiB: 3072, MoeCacheCPUShare: 0.50}, hFull, 1500, TuneCandidateOpts{
		Hardware:       hw,
		ExpertMiBLayer: 250,
		DraftPath:      draftPath,
		HasMTP:         true,
	})
	names := make([]string, len(cands))
	for i, c := range cands {
		names[i] = c.Name
	}
	// Expect MoE CPU-share sweep (0.00, 0.25, 0.75; skipping stock 0.50), CPU thread sweep (8, 4),
	// ngram-mod, draft-dflash2 n-max sweep (n2, n4, n8, n16), AND simultaneous draft-mtp sweep (n2, n4, n8).
	for _, want := range []string{
		"stock", "moeshare-00", "moeshare-25", "moeshare-75",
		"threads-8", "threads-4",
		"spec-ngram-mod",
		"spec-draft-dflash2-n2", "spec-draft-dflash2-n4", "spec-draft-dflash2-n8", "spec-draft-dflash2-n16",
		"spec-draft-mtp-n2", "spec-draft-mtp-n4", "spec-draft-mtp-n8",
	} {
		if !slices.Contains(names, want) {
			t.Errorf("missing expected candidate %q in %v", want, names)
		}
	}
	if slices.Contains(names, "moeshare-50") {
		t.Errorf("should not duplicate stock share 0.50: %v", names)
	}
	for _, c := range cands {
		if c.Name == "spec-draft-dflash2-n8" {
			line := strings.Join(c.Args, " ")
			if c.SpecType != "draft-dflash2" || c.SpecDraftModel != draftPath || c.SpecDraftNMax != 8 ||
				!strings.Contains(line, "--spec-type draft-dflash2") || !strings.Contains(line, "--spec-draft-model "+draftPath) || !strings.Contains(line, "--spec-draft-n-max 8") {
				t.Fatalf("unexpected draft-dflash2 candidate: %+v", c)
			}
		}
	}

	// Built-in MTP head (no external drafter) generates draft-mtp challengers.
	candsMTP := GenerateTuneCandidatesWith([]string{"-m", "mtp.gguf", "-b", "4096", "-ub", "512"}, nil, []probe.GPU{gpu}, fit.Shape{}, hFull, 2048, TuneCandidateOpts{HasMTP: true})
	var mtpNames []string
	for _, c := range candsMTP {
		mtpNames = append(mtpNames, c.Name)
	}
	if !slices.Contains(mtpNames, "spec-draft-mtp-n2") || !slices.Contains(mtpNames, "spec-draft-mtp-n4") || !slices.Contains(mtpNames, "spec-draft-mtp-n8") {
		t.Fatalf("expected draft-mtp challengers, got %v", mtpNames)
	}

	// Older llama-server lacking --moe-cache-cpu-share and draft-* skips unsupported challengers safely
	// (while still allowing supported ngram-mod when advertised by --help).
	candsOld := GenerateTuneCandidatesWith(baseArgs, nil, []probe.GPU{gpu}, fit.Shape{NCpuMoe: 40, MoeCacheMiB: 3072}, hOld, 1500, TuneCandidateOpts{
		Hardware:  hw,
		DraftPath: draftPath,
		HasMTP:    true,
	})
	for _, c := range candsOld {
		if strings.HasPrefix(c.Name, "moeshare-") || strings.HasPrefix(c.Name, "spec-draft-") {
			t.Fatalf("old llama-server must skip unsupported challengers, got %q", c.Name)
		}
	}
}

func TestLlamaTuneRunnerWithFakeLlama(t *testing.T) {
	dir := t.TempDir()
	bin := filepath.Join(dir, "fakellama")
	cmd := exec.Command("go", "build", "-o", bin, "../internal/fakellama")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build fakellama: %v\n%s", err, out)
	}
	runner := &LlamaTuneRunner{
		Bin:         bin,
		LogDir:      dir,
		LoadTimeout: 15 * time.Second,
		ReqTimeout:  15 * time.Second,
		MaxTokens:   16,
	}
	cand := TuneCandidate{
		Name: "stock",
		Args: []string{"-m", "fake.gguf", "-ngl", "999", "-np", "1", "-c", "2048", "-a", "tune"},
	}
	samples, err := runner.Run(context.Background(), cand, tuneSeedPass1)
	if err != nil {
		t.Fatalf("LlamaTuneRunner.Run: %v", err)
	}
	if len(samples) != len(TuneProbes) {
		t.Fatalf("got %d samples, want %d", len(samples), len(TuneProbes))
	}
	if !PairedSamples(samples, samples) {
		t.Fatalf("samples failed self-parity: %+v", samples)
	}
}
