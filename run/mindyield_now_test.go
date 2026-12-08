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
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/run"
	"github.com/CharlesMod/easyEngine/yield"
)

type stubYieldOS struct{}

func (stubYieldOS) Launches() []yield.Launch              { return nil }
func (stubYieldOS) Openers(func(int) bool) map[int]string { return nil }
func (stubYieldOS) Adapter(string)                        {}
func (stubYieldOS) Under(int, int) bool                   { return false }
func (stubYieldOS) Close()                                {}

func yieldNowEnv(t *testing.T, gameMiB *atomic.Int32) (*testkit.Env, *run.Supervisor) {
	t.Helper()
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.InstallFake()
	if err := os.WriteFile(filepath.Join(e.Data, "state.json"), []byte(`{"mode":"local","backend":"fake","kv_type":"q4_0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(e.Ctl, "mine.gguf")
	testkit.WriteGGUF(t, e.Ctl, "mine.gguf", true)

	cfg := e.Config()
	cfg.NoAutoStart = true
	cfg.StartSleeping = true
	cfg.Sense = func(ctx context.Context, ours []int, host int) gpusense.Picture {
		g := int(gameMiB.Load())
		var procs []gpusense.Process
		if g > 0 {
			procs = append(procs, gpusense.Process{PID: 99999, Name: "gta6.exe", Adapter: 0, DedicatedMiB: g})
		}
		return gpusense.Picture{
			Adapters:  []gpusense.Adapter{{Index: 0, Vendor: "nvidia", VendorID: 0x10de, Name: "RTX 5080", UUID: "GPU-fake-0", DedicatedMiB: 16303, UsedMiB: g}},
			Processes: procs,
			Sources:   map[string]string{"fake": "ok"},
		}
	}
	cfg.Others = func(context.Context, probe.GPU, []int) (int, error) { return int(gameMiB.Load()), nil }
	cfg.Yield = &run.YieldConfig{
		Every:  25 * time.Millisecond,
		Policy: yield.Config{Grace: 50 * time.Millisecond, Steady: 120 * time.Millisecond, Floor: 256},
		OS:     func() yield.OS { return stubYieldOS{} },
		Procs: func(ctx context.Context, as []gpusense.Adapter) []gpusense.Process {
			if g := int(gameMiB.Load()); g > 0 {
				return []gpusense.Process{{PID: 99999, Name: "gta6.exe", Adapter: 0, DedicatedMiB: g}}
			}
			return nil
		},
	}

	s := e.StartSup(cfg)
	ask := run.MindAsk{Name: "bonfire"}
	ask.Path = modelPath
	ask.Ctx, ask.Slots, ask.Cards = 4096, 1, []int{0}
	s.Register(ask)
	if _, err := s.StartMind(context.Background(), ask); err != nil {
		t.Fatalf("StartMind bonfire: %v", err)
	}
	return e, s
}

func mindPhase(s *run.Supervisor, name string) string {
	for _, m := range s.Minds() {
		if m.Name == name {
			return m.Phase
		}
	}
	return ""
}

func TestYieldNowStopsMindsHoldsAndHandsOffToAutoYield(t *testing.T) {
	var gameMiB atomic.Int32
	_, s := yieldNowEnv(t, &gameMiB)

	if mindPhase(s, "bonfire") != "ready" {
		t.Fatalf("expected bonfire ready before yield, got %q", mindPhase(s, "bonfire"))
	}

	// Pre-emptive yield before launching the game.
	res := s.YieldNow(context.Background(), run.YieldAsk{Reason: "GTA VI", HoldS: 1})
	if res.Status != "yielded" || !res.Away || !res.Manual {
		t.Fatalf("unexpected YieldNow result: %+v", res)
	}
	if len(res.Stopped) != 1 || res.Stopped[0] != "bonfire" {
		t.Fatalf("expected stopped=[bonfire], got %v", res.Stopped)
	}
	// Synchronous guarantee: bonfire is already stopped when YieldNow returns.
	if p := mindPhase(s, "bonfire"); p != "stopped" && p != "" {
		t.Fatalf("expected bonfire stopped immediately after YieldNow, phase=%q", p)
	}
	if !s.MindsAway() {
		t.Fatal("expected MindsAway() == true")
	}

	// Simulate GTA VI launching and grabbing 14 GB during the 1s hold window.
	gameMiB.Store(14000)

	// Wait past HoldS (1s) + Steady (120ms): auto-yield handoff must keep bonfire away!
	time.Sleep(1350 * time.Millisecond)
	if !s.MindsAway() || (mindPhase(s, "bonfire") != "stopped" && mindPhase(s, "bonfire") != "") {
		t.Fatalf("expected bonfire to stay yielded while game holds 14 GB (away=%v phase=%q)", s.MindsAway(), mindPhase(s, "bonfire"))
	}

	// Game exits: auto-yield sees VRAM clear and brings bonfire back automatically.
	gameMiB.Store(0)
	until(t, "bonfire restored after game exits", func() bool {
		return !s.MindsAway() && mindPhase(s, "bonfire") == "ready"
	})
}

func TestYieldNowReleaseAndHTTPAPI(t *testing.T) {
	var gameMiB atomic.Int32
	_, s := yieldNowEnv(t, &gameMiB)

	a := &api.API{S: s}
	srv := httptest.NewServer(a.Handler())
	t.Cleanup(srv.Close)

	doJSON := func(method, path string, body any) (int, run.YieldResult) {
		var r *bytes.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			r = bytes.NewReader(b)
		} else {
			r = bytes.NewReader(nil)
		}
		req, _ := http.NewRequest(method, srv.URL+path, r)
		req.Header.Set("X-Easy-Engine", "1")
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var out run.YieldResult
		_ = json.NewDecoder(resp.Body).Decode(&out)
		return resp.StatusCode, out
	}

	// POST /engine/v1/yield stops bonfire immediately.
	code, res := doJSON(http.MethodPost, "/engine/v1/yield", run.YieldAsk{Reason: "pre-game", HoldS: 60, SkipSave: true})
	if code != 200 || res.Status != "yielded" || !res.Away || len(res.Stopped) != 1 {
		t.Fatalf("POST /engine/v1/yield: code=%d res=%+v", code, res)
	}

	// GET /engine/v1/yield reports active manual yield.
	code, st := doJSON(http.MethodGet, "/engine/v1/yield", nil)
	if code != 200 || !st.Away || !st.Manual || st.Reason != "pre-game" {
		t.Fatalf("GET /engine/v1/yield: code=%d st=%+v", code, st)
	}

	// Incoming chat request while yielded gets 503 minds_away (does NOT wake bonfire).
	chatReq, _ := http.NewRequest(http.MethodPost, srv.URL+"/minds/bonfire/v1/chat/completions", bytes.NewBufferString(`{"messages":[{"role":"user","content":"hi"}]}`))
	chatReq.Header.Set("Content-Type", "application/json")
	chatReq.Header.Set("X-Easy-Engine", "1")
	chatResp, err := http.DefaultClient.Do(chatReq)
	if err != nil {
		t.Fatal(err)
	}
	chatResp.Body.Close()
	if chatResp.StatusCode != 503 {
		t.Fatalf("expected 503 minds_away while yielded, got %d", chatResp.StatusCode)
	}

	// DELETE /engine/v1/yield releases immediately and restores bonfire without waiting 60s.
	code, rel := doJSON(http.MethodDelete, "/engine/v1/yield", nil)
	if code != 200 || rel.Status != "released" {
		t.Fatalf("DELETE /engine/v1/yield: code=%d rel=%+v", code, rel)
	}
	until(t, "bonfire restored immediately on release", func() bool {
		return !s.MindsAway() && mindPhase(s, "bonfire") == "ready"
	})
}

func TestYieldNowWatchPID(t *testing.T) {
	var gameMiB atomic.Int32
	_, s := yieldNowEnv(t, &gameMiB)

	cmd := exec.Command("sleep", "10")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}
	})

	res := s.YieldNow(context.Background(), run.YieldAsk{Reason: "dummy-game", Pid: cmd.Process.Pid})
	if !res.Away || res.WatchPID != cmd.Process.Pid {
		t.Fatalf("expected watch_pid=%d, got %+v", cmd.Process.Pid, res)
	}
	time.Sleep(250 * time.Millisecond)
	if !s.MindsAway() {
		t.Fatal("expected bonfire to stay yielded while watched PID is alive")
	}

	_ = cmd.Process.Kill()
	_ = cmd.Wait()
	until(t, "bonfire restored after watched PID exits", func() bool {
		return !s.MindsAway() && mindPhase(s, "bonfire") == "ready"
	})
}

type eventYieldOS struct {
	mu       sync.Mutex
	launches []yield.Launch
	openers  map[int]string
	launchCh chan struct{}
	openCh   chan struct{}
}

func newEventYieldOS() *eventYieldOS {
	return &eventYieldOS{
		openers:  map[int]string{},
		launchCh: make(chan struct{}, 4),
		openCh:   make(chan struct{}, 4),
	}
}

func (o *eventYieldOS) Launches() []yield.Launch {
	o.mu.Lock()
	defer o.mu.Unlock()
	return append([]yield.Launch(nil), o.launches...)
}

func (o *eventYieldOS) Openers(skip func(int) bool) map[int]string {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := map[int]string{}
	for pid, name := range o.openers {
		if skip != nil && skip(pid) {
			continue
		}
		out[pid] = name
	}
	return out
}

func (o *eventYieldOS) Adapter(string)    {}
func (o *eventYieldOS) Under(int, int) bool { return false }
func (o *eventYieldOS) Close()            {}
func (o *eventYieldOS) Watch() yield.Words {
	return yield.Words{Launches: o.launchCh, Opens: o.openCh, Stop: func() {}}
}

func TestMindYieldInstantOnGPUOpenAndLauncherGame(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.InstallFake()
	if err := os.WriteFile(filepath.Join(e.Data, "state.json"), []byte(`{"mode":"local","backend":"fake","kv_type":"q4_0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(e.Ctl, "mine.gguf")
	testkit.WriteGGUF(t, e.Ctl, "mine.gguf", true)

	eos := newEventYieldOS()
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
	cfg.Yield = &run.YieldConfig{
		Every:  10 * time.Second, // long ticker proves kernel event wakes immediately without polling
		Policy: yield.Config{Grace: 50 * time.Millisecond, Steady: 100 * time.Millisecond, Floor: 256},
		Except: []string{"294100"},
		OS:     func() yield.OS { return eos },
		Procs:  func(ctx context.Context, as []gpusense.Adapter) []gpusense.Process { return nil },
	}

	s := e.StartSup(cfg)
	ask := run.MindAsk{Name: "bonfire"}
	ask.Path = modelPath
	ask.Ctx, ask.Slots, ask.Cards = 4096, 1, []int{0}
	s.Register(ask)
	if _, err := s.StartMind(context.Background(), ask); err != nil {
		t.Fatalf("StartMind bonfire: %v", err)
	}

	// StartMind pokes mindYieldLoop immediately, so armWatch + baseline finish right away.
	time.Sleep(60 * time.Millisecond)

	// 0. Excepted Steam AppID (294100 = RimWorld) must NOT trigger yield.
	eos.mu.Lock()
	eos.launches = []yield.Launch{{PID: 66666, Kind: "steam", AppID: "294100", Exe: "RimWorldLinux"}}
	eos.mu.Unlock()
	eos.launchCh <- struct{}{}
	time.Sleep(80 * time.Millisecond)
	if s.MindsAway() || mindPhase(s, "bonfire") != "ready" {
		t.Fatalf("excepted AppID 294100 should not yield bonfire (away=%v phase=%s)", s.MindsAway(), mindPhase(s, "bonfire"))
	}
	eos.mu.Lock()
	eos.launches = nil
	eos.mu.Unlock()

	// 1. Direct Wine / GTA VI process opens /dev/nvidia0 with 0 MiB allocated yet -> instant yield!
	eos.mu.Lock()
	eos.openers[77777] = "GTA6.exe"
	eos.mu.Unlock()
	eos.openCh <- struct{}{}

	until(t, "bonfire yielded immediately on GPU device open before VRAM alloc", func() bool {
		return s.MindsAway() && mindPhase(s, "bonfire") == "stopped"
	})

	// Close the GPU opener -> bonfire restores after steady window.
	eos.mu.Lock()
	delete(eos.openers, 77777)
	eos.mu.Unlock()
	eos.openCh <- struct{}{} // marks gone -> starts steady clock
	time.Sleep(150 * time.Millisecond)
	eos.openCh <- struct{}{} // steady elapsed -> restores bonfire
	until(t, "bonfire restored after GPU opener closes", func() bool {
		return !s.MindsAway() && mindPhase(s, "bonfire") == "ready"
	})
	time.Sleep(60 * time.Millisecond)

	// 2. Steam / umu launcher starts a non-excepted game -> instant yield!
	eos.mu.Lock()
	eos.launches = []yield.Launch{{PID: 88888, Kind: "umu", Exe: "larp.exe"}}
	eos.mu.Unlock()
	eos.launchCh <- struct{}{}

	until(t, "bonfire yielded immediately on umu game launch", func() bool {
		return s.MindsAway() && mindPhase(s, "bonfire") == "stopped"
	})
}

func TestMindYieldRestoresAfterGameWhenDesktopAppOpensMidGame(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.InstallFake()
	if err := os.WriteFile(filepath.Join(e.Data, "state.json"), []byte(`{"mode":"local","backend":"fake","kv_type":"q4_0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(e.Ctl, "mine.gguf")
	testkit.WriteGGUF(t, e.Ctl, "mine.gguf", true)

	eos := newEventYieldOS()
	var (
		procMu sync.Mutex
		procs  []gpusense.Process
	)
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
	cfg.Yield = &run.YieldConfig{
		Every:  30 * time.Millisecond,
		Policy: yield.Config{Grace: 80 * time.Millisecond, Steady: 10 * time.Second, Floor: 512},
		OS:     func() yield.OS { return eos },
		Procs: func(ctx context.Context, as []gpusense.Adapter) []gpusense.Process {
			procMu.Lock()
			defer procMu.Unlock()
			return append([]gpusense.Process(nil), procs...)
		},
	}

	s := e.StartSup(cfg)
	ask := run.MindAsk{Name: "bonfire"}
	ask.Path = modelPath
	ask.Ctx, ask.Slots, ask.Cards = 4096, 1, []int{0}
	s.Register(ask)
	if _, err := s.StartMind(context.Background(), ask); err != nil {
		t.Fatalf("StartMind bonfire: %v", err)
	}
	time.Sleep(60 * time.Millisecond)

	// 1. Game launches via umu-run -> bonfire yields immediately.
	eos.mu.Lock()
	eos.launches = []yield.Launch{{PID: 88888, Kind: "umu", Exe: "larp.exe"}}
	eos.mu.Unlock()
	eos.launchCh <- struct{}{}
	until(t, "bonfire yielded for umu game", func() bool {
		return s.MindsAway() && mindPhase(s, "bonfire") == "stopped"
	})

	// YieldStatus must expose the auto-yield reason and mind list.
	st := s.YieldStatus()
	if !st.Away || st.Manual || !strings.Contains(st.Reason, "larp.exe") || len(st.Minds) != 1 || st.Minds[0] != "bonfire" {
		t.Fatalf("expected auto-yield metadata in YieldStatus, got %+v", st)
	}

	// 2. While the game is running, an unignored desktop app (e.g. Electron chat app)
	//    opens /dev/nvidia0 and holds 280 MiB (under floor=512, above floor/2=256).
	eos.mu.Lock()
	eos.openers[27064] = "ElectronChat"
	eos.mu.Unlock()
	procMu.Lock()
	procs = []gpusense.Process{{Adapter: 0, PID: 27064, Name: "ElectronChat", DedicatedMiB: 280}}
	procMu.Unlock()

	// 3. Game exits while ElectronChat stays open with 280 MiB.
	//    bonfire MUST restore after Grace (80ms), NOT wait for Steady (10s) and NOT deadlock!
	eos.mu.Lock()
	eos.launches = nil
	eos.mu.Unlock()
	eos.launchCh <- struct{}{}

	until(t, "bonfire restored after game exited despite desktop app staying open", func() bool {
		return !s.MindsAway() && mindPhase(s, "bonfire") == "ready"
	})

	// 4. Verify ReleaseYield can immediately unstick an active auto-yield even if a game is listed.
	eos.mu.Lock()
	eos.launches = []yield.Launch{{PID: 88889, Kind: "umu", Exe: "stuck.exe"}}
	eos.mu.Unlock()
	eos.launchCh <- struct{}{}
	until(t, "bonfire yielded for second umu game", func() bool {
		return s.MindsAway() && mindPhase(s, "bonfire") == "stopped"
	})
	eos.mu.Lock()
	eos.launches = nil
	eos.mu.Unlock()
	// Even before Grace elapses (set a long grace via immediate release), ReleaseYield forces restore!
	s.ReleaseYield(context.Background())
	until(t, "bonfire restored immediately via ReleaseYield on auto-yield", func() bool {
		return !s.MindsAway() && mindPhase(s, "bonfire") == "ready"
	})
}
