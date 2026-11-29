package run

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

// Re-forming a mind (docs/ENGINE.md section 7o): POST /engine/v1/minds/<name>/shape
// {"slots", "ctx_per_slot"}. The engine holds new calls to the mind at its door (they wait, they
// are not refused), lets the calls in the air land (up to a bound), saves every slot, lays the
// server again in the new shape, lays back each saved slot whose tokens fit the new slot, opens
// the door, and keeps the shape in serve --minds FILE for its next start. A shape that does not
// fit puts the old one back.

// ShapeAsk is the body of POST /engine/v1/minds/<name>/shape.
type ShapeAsk struct {
	Slots      int `json:"slots"`
	CtxPerSlot int `json:"ctx_per_slot"`
	// DrainS bounds the wait for calls in the air, in seconds (0: 120). A call still in the air
	// at the bound is cut off, and said.
	DrainS float64 `json:"drain_s,omitempty"`
}

// Reshaped is the answer: the mind in its shape now, the shape it had, and how long each step took.
type Reshaped struct {
	Mind     Mind        `json:"mind"`
	From     [2]int      `json:"from"` // slots, ctx_per_slot before
	To       [2]int      `json:"to"`   // asked
	PutBack  bool        `json:"put_back,omitempty"`
	Why      string      `json:"why,omitempty"`
	Held     int         `json:"held"`    // calls that waited at the door
	CutOff   int         `json:"cut_off"` // calls still in the air at the bound
	DrainMax float64     `json:"drain_bound_s"`
	Saved    map[int]int `json:"saved"` // tokens saved, by slot
	Kept     string      `json:"kept"`  // where the shape is kept for the next start, or why not
	Steps    []Took      `json:"steps"`
	TookS    float64     `json:"took_s"`
}

// SetMindsFile names serve --minds FILE, where a re-formed shape is written for the next start.
func (s *Supervisor) SetMindsFile(path string) {
	if path != "" {
		if abs, err := filepath.Abs(path); err == nil {
			path = abs
		}
	}
	s.minds.mu.Lock()
	s.minds.file = path
	s.minds.mu.Unlock()
}

// MindEnter is the door of /minds/<name>/...: while the mind is re-formed the call waits here (the
// re-forming ending is its event); then, if the mind is ready, the call is counted in the air until
// leave. ok is false when no mind of that name is ready.
func (s *Supervisor) MindEnter(ctx context.Context, name string) (url string, leave func(), ok bool) {
	s.minds.mu.Lock()
	for {
		ch := s.minds.shaping[name]
		if ch == nil {
			break
		}
		if s.minds.held == nil {
			s.minds.held = map[string]int{}
		}
		s.minds.held[name]++
		s.minds.mu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
		}
		s.minds.mu.Lock()
		s.minds.held[name]--
		if ctx.Err() != nil {
			s.minds.mu.Unlock()
			return "", nil, false
		}
	}
	m, found := s.minds.m[name]
	if found && m.Phase == "starting" { // laid but loading (its caller left): its load ending is the event
		s.minds.mu.Unlock()
		select {
		case <-m.ready:
		case <-ctx.Done():
			return "", nil, false
		}
		s.minds.mu.Lock()
		m, found = s.minds.m[name]
	}
	defer s.minds.mu.Unlock()
	if !found || m.Phase != "ready" {
		return "", nil, false
	}
	m.InFlight++
	var once bool
	return fmt.Sprintf("http://127.0.0.1:%d", m.Port), func() {
		s.minds.mu.Lock()
		defer s.minds.mu.Unlock()
		if once {
			return
		}
		once = true
		m.InFlight--
		if m.InFlight == 0 && m.drained != nil {
			close(m.drained)
			m.drained = nil
		}
	}, true
}

// slotsNow asks a ready mind's server what each slot is doing (llama-server GET /slots).
func slotsNow(url string) []SlotNow {
	// Clock: a timeout on one call (the server's own, on this machine).
	c := &http.Client{Timeout: 3 * time.Second}
	r, err := c.Get(url + "/slots")
	if err != nil {
		return nil
	}
	defer r.Body.Close()
	var raw []struct {
		ID   int  `json:"id"`
		Busy bool `json:"is_processing"`
	}
	if r.StatusCode != 200 || json.NewDecoder(io.LimitReader(r.Body, 1<<22)).Decode(&raw) != nil {
		return nil
	}
	out := make([]SlotNow, 0, len(raw))
	for _, x := range raw {
		out = append(out, SlotNow{ID: x.ID, Busy: x.Busy})
	}
	return out
}

// Reshape is POST /engine/v1/minds/<name>/shape. It answers once the mind is ready again, in the
// new shape or the old.
func (s *Supervisor) Reshape(name string, in ShapeAsk) (out Reshaped, err error) {
	t0, last := time.Now(), time.Now()
	out = Reshaped{To: [2]int{in.Slots, in.CtxPerSlot}, Saved: map[int]int{}}
	step := func(n string) {
		now := time.Now()
		out.Steps = append(out.Steps, Took{n, now.Sub(last).Seconds()})
		last = now
	}
	if in.Slots < 1 || in.CtxPerSlot < 256 {
		return out, &MindError{Status: 400, Code: "bad_request", Msg: "body must be {\"slots\": n >= 1, \"ctx_per_slot\": n >= 256}"}
	}
	out.DrainMax = in.DrainS
	if out.DrainMax <= 0 {
		out.DrainMax = 120
	}
	s.minds.mu.Lock()
	ask, named := s.minds.asks[name]
	m, laid := s.minds.m[name]
	if !named {
		s.minds.mu.Unlock()
		return out, &MindError{Status: 404, Code: "mind_unknown", Msg: "no mind of that name"}
	}
	if s.minds.shaping[name] != nil {
		s.minds.mu.Unlock()
		return out, &MindError{Status: 409, Code: "conflict", Msg: "the mind is being laid or re-formed already"}
	}
	out.From = [2]int{ask.Slots, ask.Ctx}
	next := ask
	next.Slots, next.Ctx, next.Lazy = in.Slots, in.CtxPerSlot, false
	if !laid || m.Phase != "ready" { // not running: its next laying takes the shape
		s.minds.asks[name] = next
		s.minds.mu.Unlock()
		out.Why = "the mind is not running: its next laying takes this shape"
		out.Kept = s.keepShape(name, next)
		out.Mind = Mind{Name: name, Path: ask.Path, Cards: ask.Cards, Phase: "stopped"}
		return out, nil
	}
	if s.minds.shaping == nil {
		s.minds.shaping = map[string]chan struct{}{}
	}
	door := make(chan struct{})
	s.minds.shaping[name] = door // from here a new call waits at the door
	var drained chan struct{}
	if m.InFlight > 0 {
		drained = make(chan struct{})
		m.drained = drained
	}
	s.minds.mu.Unlock()
	defer func() {
		s.minds.mu.Lock()
		out.Held = s.minds.held[name]
		delete(s.minds.shaping, name)
		s.minds.mu.Unlock()
		close(door)
	}()
	s.logf("mind %s: re-forming %d x %d -> %d x %d", name, out.From[0], out.From[1], in.Slots, in.CtxPerSlot)
	if drained != nil {
		select {
		case <-drained:
		// Clock: a moment the caller chose (drain_s): calls still in the air then are cut off.
		case <-time.After(time.Duration(out.DrainMax * float64(time.Second))):
			s.minds.mu.Lock()
			out.CutOff = m.InFlight
			s.minds.mu.Unlock()
		}
	}
	step("drain")
	out.Saved = s.saveMindSlots(m.Mind)
	step("save")
	s.minds.mu.Lock()
	delete(s.minds.m, name)
	s.minds.mu.Unlock()
	if m.proc != nil {
		m.proc.Stop(10 * time.Second) // the lifecycle's own grace before a kill
	}
	if in.Slots != out.From[0] { // the slots are others: every attachment's seat ends
		s.endSeats(name)
		s.resizeKept(name, in.Slots)
	}
	step("stop")
	got, err := s.StartMind(context.Background(), next)
	if err != nil || got.Phase != "ready" {
		out.PutBack = true
		if err != nil {
			out.Why = "the new shape was refused: " + err.Error()
		} else {
			out.Why = "the new shape did not come up: " + got.Why
		}
		s.logf("mind %s: %s; putting the old shape back", name, out.Why)
		s.minds.mu.Lock()
		if g := s.minds.m[name]; g != nil && g.proc != nil && !g.proc.Exited() {
			delete(s.minds.m, name)
			s.minds.mu.Unlock()
			g.proc.Stop(10 * time.Second)
		} else {
			s.minds.mu.Unlock()
		}
		step("refused")
		got, err = s.StartMind(context.Background(), ask)
		if err != nil {
			return out, err
		}
	} else {
		out.Kept = s.keepShape(name, next)
	}
	out.Steps = append(out.Steps, got.Load...)
	out.Mind = got
	out.TookS = time.Since(t0).Seconds()
	s.logf("mind %s: re-formed to %d x %d in %.2fs %v", name, got.Shape.Slots, got.Shape.CtxPerSlot, out.TookS, out.Steps)
	return out, nil
}

// resizeKept keeps a mind's kept names across a change of its slot count (slot i stays slot i).
func (s *Supervisor) resizeKept(name string, n int) {
	var kept []string
	b, err := os.ReadFile(filepath.Join(s.mindSlots(name), keptFile))
	if err != nil || json.Unmarshal(b, &kept) != nil {
		return
	}
	nk := make([]string, n)
	copy(nk, kept)
	s.saveKept(name, nk)
}

// keepShape writes a re-formed mind's shape into serve --minds FILE (its other fields as they are),
// so the engine's next start lays it in this shape. It answers where, or why not.
func (s *Supervisor) keepShape(name string, a MindAsk) string {
	s.minds.mu.Lock()
	file := s.minds.file
	s.minds.mu.Unlock()
	if file == "" {
		return "not kept: the engine was not started with --minds FILE"
	}
	b, err := os.ReadFile(file)
	var list []map[string]any
	if err == nil {
		err = json.Unmarshal(b, &list)
	}
	if err != nil {
		return "not kept: " + err.Error()
	}
	found := false
	for _, e := range list {
		if e["name"] == name {
			e["slots"], e["ctx_per_slot"], found = a.Slots, a.Ctx, true
		}
	}
	if !found {
		return "not kept: " + file + " does not name " + name
	}
	nb, _ := json.MarshalIndent(list, "", " ")
	if os.WriteFile(file+".prev", b, 0o644) != nil || os.WriteFile(file+".new", append(nb, '\n'), 0o644) != nil || os.Rename(file+".new", file) != nil {
		return "not kept: could not write " + file
	}
	return file
}
