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
