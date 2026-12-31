//go:build !windows

package run_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/run"
)

// turnsEnv is an engine with no model of its own and a card that holds one mind at a time: the
// card is 16384 MiB, 9800 of it another program's, and each fake mind holds 5500 + 0.05 per token.
// The room is sensed from the fake servers that live (their vram.<pid> files).
func turnsEnv(t *testing.T, chatDelay string) (*testkit.Env, *run.Supervisor) {
	return turnsEnvPer(t, chatDelay, "")
}

// turnsEnvPer is turnsEnv with each fake mind's card memory per token of ctx named (per "" keeps 0.05).
func turnsEnvPer(t *testing.T, chatDelay, per string) (*testkit.Env, *run.Supervisor) {
	t.Helper()
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.InstallFake()
	if per != "" {
		e.Llama["FAKELLAMA_VRAM_PER_TOKEN"] = per
		e.Llama["FAKELLAMA_VRAM_BASE_MIB"] = "227"
	}
	if chatDelay != "" {
		e.Llama["FAKELLAMA_CHAT_DELAY"] = chatDelay
	}
	if err := os.WriteFile(filepath.Join(e.Data, "state.json"), []byte(`{"mode":"local","backend":"fake","kv_type":"q4_0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	testkit.WriteGGUF(t, e.Ctl, "mine.gguf", true)
	cfg := e.Config()
	cfg.Sense = func(ctx context.Context, ours []int, host int) gpusense.Picture {
		procs := []gpusense.Process{{PID: 4242, Name: "browser", Adapter: 0, DedicatedMiB: 9800}}
		used := 9800
		files, _ := filepath.Glob(filepath.Join(e.Ctl, "vram.*"))
		for _, f := range files {
			pid, _ := strconv.Atoi(strings.TrimPrefix(filepath.Ext(f), "."))
			if syscall.Kill(pid, 0) != nil {
				continue
			}
			b, _ := os.ReadFile(f)
			mib, _ := strconv.Atoi(strings.TrimSpace(string(b)))
			procs = append(procs, gpusense.Process{PID: pid, Name: "llama-server", Adapter: 0, DedicatedMiB: mib})
			used += mib
		}
		return gpusense.Picture{
			Adapters:  []gpusense.Adapter{{Index: 0, Vendor: "nvidia", VendorID: 0x10de, Name: "Fake GPU", UUID: "GPU-fake-0", DedicatedMiB: 16384, UsedMiB: used}},
			Processes: procs, Sources: map[string]string{"fake": "ok"},
		}
	}
	cfg.Others = func(context.Context, probe.GPU, []int) (int, error) { return 0, nil }
	if per != "" { // a mind's card memory is read back from the fake server's own word, as nvidia-smi would say it
		cfg.Measure = func(_ context.Context, pid int) (int, error) {
			b, err := os.ReadFile(filepath.Join(e.Ctl, fmt.Sprintf("vram.%d", pid)))
			if err != nil {
				return 0, err
			}
			return strconv.Atoi(strings.TrimSpace(string(b)))
		}
	}
	return e, e.StartSup(cfg)
}

func mindAsk(e *testkit.Env, name string, turns bool) run.MindAsk {
	a := run.MindAsk{Name: name, Turns: turns, Sleep: false}
	a.Path = e.Ctl + "/mine.gguf"
	a.Ctx, a.Slots, a.Cards = 8192, 1, []int{0}
	a.MarginMiB = 655 // the engine's own margin on this 16384 MiB card: these tests size the card to it (a mind's default is 128)
	return a
}

// callMind is one call through the door at a priority: the name of the mind that answered.
func callMind(s *run.Supervisor, name string, prio int) (string, bool) {
	url, leave, ok := s.MindEnter(run.WithPriority(context.Background(), prio), name)
	if !ok {
		return "", false
	}
	defer leave()
	r, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		return "", false
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	return string(b), r.StatusCode == 200
}

// until polls cond (a call in the air and a held door say nothing on the hub).
func until(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatalf("timed out waiting for: %s", what)
}

func phaseOf(s *run.Supervisor, name string) string {
	for _, m := range s.Minds() {
		if m.Name == name && m.Phase != "stopped" {
			return m.Phase
		}
	}
	return "asleep"
}

func inFlight(s *run.Supervisor, name string) int {
	for _, m := range s.Minds() {
		if m.Name == name {
			return m.InFlight
		}
	}
	return -1
}

func nameTurns(t *testing.T, s *run.Supervisor, e *testkit.Env, names ...string) {
	t.Helper()
	for _, n := range names {
		s.Register(mindAsk(e, n, true))
	}
}

func TestMindsTakeTurns(t *testing.T) {
	e, s := turnsEnv(t, "")
	nameTurns(t, s, e, "a", "b")
	// A is laid by its own ask: it fits alone
	if _, err := s.StartMind(context.Background(), mindAsk(e, "a", true)); err != nil {
		t.Fatal(err)
	}
	// B does not fit beside it: its call puts the idle A to sleep, B answers
	if _, ok := callMind(s, "b", 0); !ok {
		t.Fatal("b did not answer")
	}
	if phaseOf(s, "a") != "asleep" || phaseOf(s, "b") != "ready" {
		t.Fatalf("a %s b %s", phaseOf(s, "a"), phaseOf(s, "b"))
	}
	// and A's call puts B to sleep in its turn
	if _, ok := callMind(s, "a", 0); !ok {
		t.Fatal("a did not answer")
	}
	if phaseOf(s, "a") != "ready" || phaseOf(s, "b") != "asleep" {
		t.Fatalf("a %s b %s", phaseOf(s, "a"), phaseOf(s, "b"))
	}
	if n := len(e.Starts()); n != 3 {
		t.Fatalf("starts = %v", e.Starts())
	}
}

func TestMindsTurnDrainsAndHolds(t *testing.T) {
	e, s := turnsEnv(t, "1500ms")
	nameTurns(t, s, e, "a", "b")
	if _, err := s.StartMind(context.Background(), mindAsk(e, "a", true)); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	var aOK, bOK, a2OK bool
	var aDone, bDone time.Time
	wg.Add(1)
	go func() { defer wg.Done(); _, aOK = callMind(s, "a", 0); aDone = time.Now() }()
	until(t, "a's call in the air", func() bool { return inFlight(s, "a") == 1 })
	wg.Add(1)
	go func() { defer wg.Done(); _, bOK = callMind(s, "b", 0); bDone = time.Now() }()
	// B waits on A's call, holding A's door; a call that comes to A then is held, not dropped
	time.Sleep(300 * time.Millisecond) // B has made its claim (a claim says nothing on the hub)
	wg.Add(1)
	go func() { defer wg.Done(); _, a2OK = callMind(s, "a", 0) }()
	wg.Wait()
	if !aOK || !bOK || !a2OK {
		t.Fatalf("a %v b %v a2 %v", aOK, bOK, a2OK)
	}
	if !aDone.Before(bDone) {
		t.Fatalf("a's call in the air was cut: a finished %v, b %v", aDone, bDone)
	}
	if n := len(e.Starts()); n < 3 { // a, b, then a laid again for the held call
		t.Fatalf("starts = %v", e.Starts())
	}
}

func TestMindsTurnPriority(t *testing.T) {
	e, s := turnsEnv(t, "1500ms")
	nameTurns(t, s, e, "a", "b", "c")
	if _, err := s.StartMind(context.Background(), mindAsk(e, "a", true)); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() { defer wg.Done(); callMind(s, "a", 0) }()
	until(t, "a's call in the air", func() bool { return inFlight(s, "a") == 1 })
	var mu sync.Mutex
	var order []string
	for _, c := range []struct {
		name string
		prio int
	}{{"b", 5}, {"c", 1}} {
		c := c
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, ok := callMind(s, c.name, c.prio); ok {
				mu.Lock()
				order = append(order, c.name)
				mu.Unlock()
			}
		}()
		time.Sleep(300 * time.Millisecond) // b is at the gate before c comes
	}
	wg.Wait()
	if strings.Join(order, "") != "cb" {
		t.Fatalf("answered in order %v, want c then b", order)
	}
	if n := len(e.Starts()); n != 3 {
		t.Fatalf("starts = %v", e.Starts())
	}
}

func TestMindsWithoutTurnsAreAsToday(t *testing.T) {
	e, s := turnsEnv(t, "")
	// a does not take turns; b is named asleep and does not either
	if _, err := s.StartMind(context.Background(), mindAsk(e, "a", false)); err != nil {
		t.Fatal(err)
	}
	b := mindAsk(e, "b", false)
	b.Sleep = true
	s.Register(b)
	if _, ok := callMind(s, "b", 0); ok {
		t.Fatal("b answered though it does not fit")
	}
	if nr := s.MindNoRoom("b"); nr == nil || nr.Fit == nil || nr.Fit.NeedMiB <= nr.Fit.FreeMiB || s.MindNoRoom("a") != nil {
		t.Fatalf("no room not recorded for b: %+v", nr)
	}
	if phaseOf(s, "a") != "ready" || phaseOf(s, "b") != "asleep" {
		t.Fatalf("a %s b %s", phaseOf(s, "a"), phaseOf(s, "b"))
	}
	_, err := s.StartMind(context.Background(), mindAsk(e, "b", false))
	var me *run.MindError
	if !errors.As(err, &me) || me.Status != 409 || me.Code != "too_big" {
		t.Fatalf("err = %v", err)
	}
	// a turns-mind's call does not put a mind that did not opt in to sleep
	c := mindAsk(e, "c", true)
	c.Sleep = true
	s.Register(c)
	if _, ok := callMind(s, "c", 0); ok {
		t.Fatal("c answered though it does not fit")
	}
	if phaseOf(s, "a") != "ready" {
		t.Fatalf("a %s", phaseOf(s, "a"))
	}
}

// A call to a sleeping mind that cannot be woken for want of room is told so: 503 mind_no_room
// with the MiB it needs and the MiB free; a name that is no mind's stays 404 mind_unknown.
func TestMindCallNoRoomIs503(t *testing.T) {
	e, s := turnsEnv(t, "")
	if _, err := s.StartMind(context.Background(), mindAsk(e, "a", false)); err != nil {
		t.Fatal(err)
	}
	b := mindAsk(e, "b", false)
	b.Sleep = true
	s.Register(b)
	srv := httptest.NewServer((&api.API{S: s}).Handler())
	defer srv.Close()
	post := func(name string) (int, string) {
		rq, _ := http.NewRequest("POST", srv.URL+"/minds/"+name+"/v1/chat/completions", strings.NewReader(`{"messages":[]}`))
		rq.Header.Set("Content-Type", "application/json")
		rq.Header.Set("Origin", srv.URL)
		resp, err := http.DefaultClient.Do(rq)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		body, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(body)
	}
	c, body := post("b")
	if c != 503 || !strings.Contains(body, `"code":"mind_no_room"`) || !strings.Contains(body, "mind b") || !strings.Contains(body, "MiB are free") || !strings.Contains(body, "will load once the room is there") {
		t.Errorf("no room: %d %s", c, body)
	}
	if c, body := post("ghost"); c != 404 || !strings.Contains(body, "mind_unknown") {
		t.Errorf("unknown: %d %s", c, body)
	}
}

// Regression test for the turn-gate AB-BA deadlock: when a lower-priority mind
// (b, prio=5) has already claimed t.swapping to stop a victim (a) and a
// higher-priority mind (c, prio=0) arrives mid-swap and sorts into t.waiters[0],
// b must finish its swap and release t.swapping instead of blocking on
// t.waiters[0] while c blocks on t.swapping.
func TestMindsTurnNoDeadlockWhenHigherPrioArrivesMidSwap(t *testing.T) {
	e, s := turnsEnv(t, "")
	e.Llama["FAKELLAMA_SAVE_DELAY"] = "400ms"
	nameTurns(t, s, e, "a", "b", "c")
	if _, err := s.StartMind(context.Background(), mindAsk(e, "a", true)); err != nil {
		t.Fatal(err)
	}

	done := make(chan string, 2)
	go func() {
		if _, ok := callMind(s, "b", 5); ok {
			done <- "b"
		} else {
			done <- "b:fail"
		}
	}()
	// Wait until b has started laying (and entered StopMind("a") holding t.swapping).
	until(t, "b entered laying", func() bool { return phaseOf(s, "b") == "laying" })
	// Higher-priority c arrives while b is mid-swap and sorts ahead of b in t.waiters.
	go func() {
		if _, ok := callMind(s, "c", 0); ok {
			done <- "c"
		} else {
			done <- "c:fail"
		}
	}()

	got := map[string]bool{}
	dctx, dcancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer dcancel()
	for i := 0; i < 2; i++ {
		select {
		case res := <-done:
			got[res] = true
		case <-dctx.Done():
			t.Fatalf("deadlock detected while higher-priority waiter arrived mid-swap; got=%v minds=%+v", got, s.Minds())
		}
	}
	if !got["b"] || !got["c"] {
		t.Fatalf("expected both b and c to complete cleanly, got %v", got)
	}
}
