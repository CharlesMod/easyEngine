package run_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/run"
)

// fakeMax is a ctx the estimate holds on the test card by a wide margin; fake minds take 227 MiB
// and 0.00119 a token (the estimate's own slope), so the estimate is 18 MiB short, as a real one
// can be, and the book's reading is what corrects it.
const fakeMax = 8_000_000

func rangedAsk(e *testkit.Env, name string, max, floor int) run.MindAsk {
	a := mindAsk(e, name, false)
	a.MarginMiB = 128 // a mind's own default
	a.Ctx, a.CtxFloor = max, floor
	return a
}

func mindCtx(s *run.Supervisor, name string) int {
	for _, m := range s.Minds() {
		if m.Name == name {
			return m.CtxPerSlot
		}
	}
	return -1
}

// fitsAt says whether the engine's fit holds the ask at a plain ctx.
func fitsAt(t *testing.T, s *run.Supervisor, a run.MindAsk, ctx int) bool {
	t.Helper()
	q := a.FitAsk
	q.Ctx, q.CtxFloor = ctx, 0
	ans, err := s.Fit(context.Background(), q)
	if err != nil {
		t.Fatal(err)
	}
	return len(ans.Alone) > 0 && ans.Alone[0].Fits == "yes"
}

func TestRangeParse(t *testing.T) {
	var a run.MindAsk
	if err := json.Unmarshal([]byte(`{"name":"b","path":"/x.gguf","cards":[0],"ctx_per_slot":{"max":131072,"floor":65536},"margin_mib":600}`), &a); err != nil {
		t.Fatal(err)
	}
	if a.Ctx != 131072 || a.CtxFloor != 65536 || a.MarginMiB != 600 {
		t.Fatalf("range: %+v", a)
	}
	var p run.MindAsk
	if err := json.Unmarshal([]byte(`{"name":"b","ctx_per_slot":65536}`), &p); err != nil {
		t.Fatal(err)
	}
	if p.Ctx != 65536 || p.CtxFloor != 0 || p.MarginMiB != 128 {
		t.Fatalf("plain: %+v (a mind's margin defaults to 128 MiB)", p)
	}
	if err := json.Unmarshal([]byte(`{"name":"b","ctx_per_slot":{"max":100,"floor":65536}}`), &p); err == nil {
		t.Fatal("a floor over the max was taken")
	}
}

func TestAutoSlotsParseAndFill(t *testing.T) {
	var a run.MindAsk
	if err := json.Unmarshal([]byte(`{"name":"b","path":"/x.gguf","cards":[0],"slots":"auto","ctx_per_slot":{"max":131072,"floor":65536}}`), &a); err != nil {
		t.Fatal(err)
	}
	if a.Slots != 1 || a.SlotsMax != 8 || a.Ctx != 131072 || a.CtxFloor != 65536 {
		t.Fatalf("auto slots parse: %+v", a)
	}
	var b run.MindAsk
	if err := json.Unmarshal([]byte(`{"name":"b","slots":{"floor":2,"max":6},"ctx_per_slot":65536}`), &b); err != nil {
		t.Fatal(err)
	}
	if b.Slots != 2 || b.SlotsMax != 6 {
		t.Fatalf("ranged slots parse: %+v", b)
	}
	if err := json.Unmarshal([]byte(`{"name":"b","slots":"bogus"}`), &b); err == nil {
		t.Fatal("invalid slots string was accepted")
	}

	// Generous room: 1 slot hits max ctx (32768) easily and VRAM remains -> auto-fill turns up slots!
	e, s := turnsEnvPer(t, "", "0.00119")
	gen := rangedAsk(e, "small", 32768, 8192)
	gen.Slots = 1
	gen.SlotsMax = 6
	m, err := s.StartMind(context.Background(), gen)
	if err != nil || m.Phase != "ready" {
		t.Fatalf("generous start: %v %+v", err, m)
	}
	if m.Shape.CtxPerSlot != 32768 || m.Shape.Slots < 2 {
		t.Fatalf("expected max ctx 32768 and slots >= 2 when room remains, got %d x %d", m.Shape.Slots, m.Shape.CtxPerSlot)
	}
	_ = s.StopMind("small")

	// Tight room (ctx max huge): 1 slot fills the card below max -> keeps slots=1 and maximizes ctx.
	tight := rangedAsk(e, "big", fakeMax, 8192)
	tight.Slots = 1
	tight.SlotsMax = 6
	m2, err := s.StartMind(context.Background(), tight)
	if err != nil || m2.Phase != "ready" {
		t.Fatalf("tight start: %v %+v", err, m2)
	}
	if m2.Shape.Slots != 1 || m2.Shape.CtxPerSlot <= 8192 {
		t.Fatalf("expected slots=1 and maximized ctx on tight card, got %d x %d", m2.Shape.Slots, m2.Shape.CtxPerSlot)
	}
}

func TestReshapeSlotsPreservesAutoGrow(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	a := rangedAsk(e, "r", fakeMax, 8192)
	a.Slots = 1
	a.SlotsMax = 6
	m, err := s.StartMind(context.Background(), a)
	if err != nil || m.Phase != "ready" {
		t.Fatalf("start: %v %+v", err, m)
	}
	// Request 3 slots without fixing ctx_per_slot: must fill card to largest ctx fitting at 3 slots,
	// and keep the ctx range active for auto-grow.
	res, err := s.Reshape("r", run.ShapeAsk{Slots: 3})
	if err != nil || res.PutBack || res.Mind.Phase != "ready" {
		t.Fatalf("reshape to 3 slots: err=%v res=%+v", err, res)
	}
	if res.Mind.Shape.Slots != 3 || res.Mind.Shape.CtxPerSlot <= 8192 {
		t.Fatalf("expected 3 slots with maximized ctx > 8192, got %d x %d", res.Mind.Shape.Slots, res.Mind.Shape.CtxPerSlot)
	}
	var gotFloor, gotMax int
	for _, mm := range s.Minds() {
		if mm.Name == "r" {
			gotFloor, gotMax = mm.CtxFloor, mm.CtxMax
		}
	}
	if gotFloor != 8192 || gotMax != fakeMax {
		t.Fatalf("ctx auto-grow range was lost after slots-only reshape: floor=%d max=%d", gotFloor, gotMax)
	}
}

func TestRangePicksLargestThatFits(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	a := rangedAsk(e, "r", fakeMax, 8192)
	// the edge of the fit, asked before any laying (so before any reading): a step that fits, and the next that does not
	want := 8192
	for step := 1 << 23; step >= 4096; step /= 2 {
		if want+step < fakeMax && fitsAt(t, s, a, want+step) && (want+step-8192)%4096 == 0 {
			want += step
		}
	}
	if !fitsAt(t, s, a, want) || fitsAt(t, s, a, want+4096) || want <= 8192 {
		t.Fatalf("test edge %d is not an edge", want)
	}
	m, err := s.StartMind(context.Background(), a)
	if err != nil || m.Phase != "ready" {
		t.Fatalf("%v %+v", err, m)
	}
	if got := mindCtx(s, "r"); got != want || m.CtxPerSlot != want {
		t.Fatalf("picked %d (laid %d), the largest step that fits is %d", got, m.CtxPerSlot, want)
	}
}

func TestPlainIntIsUnchanged(t *testing.T) {
	e, s := turnsEnv(t, "")
	a := mindAsk(e, "p", false)
	if _, err := s.StartMind(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	if got := mindCtx(s, "p"); got != 8192 {
		t.Fatalf("plain ctx became %d", got)
	}
	for _, m := range s.Minds() {
		if m.Name == "p" && (m.CtxMax != 0 || m.CtxFloor != 0) {
			t.Fatalf("a plain mind reports a range: %+v", m)
		}
	}
}

func TestMeasuredBookBeatsEstimate(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	a := rangedAsk(e, "r", fakeMax, 8192)
	vramAt := func(ctx, credit int) (int, fit.Basis) {
		q := a.FitAsk
		q.Ctx, q.CtxFloor, q.CreditMiB = ctx, 0, credit // credit: the mind's own memory counted free
		ans, err := s.Fit(context.Background(), q)
		if err != nil || len(ans.Alone) == 0 || ans.Alone[0].Shape == nil {
			t.Fatalf("%v %+v", err, ans)
		}
		return ans.Alone[0].Shape.VRAMMiB, ans.Alone[0].Basis
	}
	// the estimate's pick and figure, before any reading is in the book
	qe := a.FitAsk
	qe.Ctx, qe.CtxFloor = fakeMax, 8192
	pre, err := s.Fit(context.Background(), qe)
	if err != nil || len(pre.Alone) == 0 || pre.Alone[0].Shape == nil {
		t.Fatalf("%v %+v", err, pre)
	}
	c := pre.Alone[0].Shape.CtxPerSlot
	first := 8192 + (c-8192)/4096*4096
	estimated, basis := vramAt(first, 0)
	if basis == fit.Measured {
		t.Fatal("measured before any reading")
	}
	if _, err := s.StartMind(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	if got := mindCtx(s, "r"); got != first {
		t.Fatalf("laid at %d, the estimate's step %d", got, first)
	}
	until(t, "the book takes the mind's reading", func() bool {
		_, basis := vramAt(first, 1<<20)
		return basis == fit.Measured
	})
	measured, _ := vramAt(first, 1<<20)
	if measured < estimated+10 {
		t.Fatalf("the book's reading %d MiB is not over the estimate's %d", measured, estimated)
	}
	s.StopMind("r")
	m, err := s.StartMind(context.Background(), a)
	if err != nil || m.Phase != "ready" {
		t.Fatalf("%v %+v", err, m)
	}
	got := mindCtx(s, "r")
	s.StopMind("r")
	if got > first {
		t.Fatalf("the measured pick %d is over the estimate's %d", got, first)
	}
	if !fitsAt(t, s, a, got) || fitsAt(t, s, a, got+4096) {
		t.Fatalf("with a measured reading the pick %d is not the edge of the fit", got)
	}
}

func startsOf(e *testkit.Env) int { return len(e.Starts()) }

func TestRangeOOMRetriesOnceThenStops(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	a := rangedAsk(e, "r", fakeMax, 8192)
	// the server's load fails just above the step under the one the estimate picks
	q := a.FitAsk
	q.Ctx, q.CtxFloor = fakeMax, 8192
	ans, err := s.Fit(context.Background(), q)
	if err != nil || len(ans.Alone) == 0 || ans.Alone[0].Shape == nil {
		t.Fatalf("%v %+v", err, ans)
	}
	est := ans.Alone[0].Shape.CtxPerSlot
	writeCtl(t, e, "oom_above", strconv.Itoa(est-4096))
	m, err := s.StartMind(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if n := startsOf(e); n != 2 || m.Phase != "ready" || m.CtxPerSlot >= est {
		t.Fatalf("starts %d, phase %s ctx %d: want one retry that comes up under %d", n, m.Phase, m.CtxPerSlot, est)
	}
	s.StopMind("r")
	// nothing loads above the floor's step: one retry, no more
	writeCtl(t, e, "oom_above", "9000")
	before := startsOf(e)
	m, err = s.StartMind(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if n := startsOf(e) - before; n != 2 || m.Phase != "ended" {
		t.Fatalf("%d starts, phase %s: want one retry and then the mind ended", n, m.Phase)
	}
}

func TestRangeGrowsWhenRoomFrees(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	x := mindAsk(e, "x", false)
	if _, err := s.StartMind(context.Background(), x); err != nil {
		t.Fatal(err)
	}
	a := rangedAsk(e, "r", fakeMax, 8192)
	m, err := s.StartMind(context.Background(), a)
	if err != nil || m.Phase != "ready" {
		t.Fatalf("%v %+v", err, m)
	}
	before := mindCtx(s, "r")
	if err := s.StopMind("x"); err != nil { // the event: x's memory is free
		t.Fatal(err)
	}
	until(t, "r grows once x is gone", func() bool { return mindCtx(s, "r") > before })
}

func TestMindsReportCtx(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	if _, err := s.StartMind(context.Background(), rangedAsk(e, "r", fakeMax, 8192)); err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(s.Minds())
	if !strings.Contains(string(b), `"ctx_per_slot"`) || !strings.Contains(string(b), `"ctx_max":8000000`) {
		t.Fatalf("minds do not report ctx: %s", b)
	}
}

// A ranged mind that sleeps is laid again at each waking, and each waking picks from the room as
// it is then: smaller beside another mind, larger once that one is gone.
func TestWakingRepicksFromTheRoom(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	a := rangedAsk(e, "r", fakeMax, 8192)
	s.Register(a)
	wake := func() int {
		t.Helper()
		m, err := s.StartMind(context.Background(), run.MindAsk{Name: "r"}) // as a call at its door wakes it
		if err != nil || m.Phase != "ready" {
			t.Fatalf("%v %+v", err, m)
		}
		got := mindCtx(s, "r")
		s.StopMind("r")
		return got
	}
	alone := wake()
	x := mindAsk(e, "x", false)
	x.Ctx = 400000 // x holds 213 MiB and 0.00119 a token of the room
	if _, err := s.StartMind(context.Background(), x); err != nil {
		t.Fatal(err)
	}
	beside := wake()
	if beside >= alone {
		t.Fatalf("beside x the mind woke at %d, alone at %d", beside, alone)
	}
	s.StopMind("x")
	// the book has learned a reading or two since, so it need not be the very same figure
	if again := wake(); again <= beside {
		t.Fatalf("with x gone it woke at %d, no larger than %d beside it (alone before: %d)", again, beside, alone)
	}
}

func TestPickIsLogged(t *testing.T) {
	e, s := turnsEnvPer(t, "", "0.00119")
	if _, err := s.StartMind(context.Background(), rangedAsk(e, "r", fakeMax, 8192)); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(e.Data, "logs", "engine.log"))
	if !strings.Contains(string(b), "mind r: ctx ") || !strings.Contains(string(b), "picked in [8192,") || !strings.Contains(string(b), "others") {
		t.Fatalf("the pick is not in the log:\n%s", b)
	}
}
