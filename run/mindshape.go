package run

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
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
	if s.minds.waiting == nil {
		s.minds.waiting, s.minds.lastUse = map[string]int{}, map[string]time.Time{}
	}
	s.minds.waiting[name]++
	s.minds.lastUse[name] = time.Now() // Clock: when the mind was last called, for whose turn is next
	s.minds.mu.Unlock()
	defer func() {
		s.minds.mu.Lock()
		s.minds.waiting[name]--
		s.turnPokeLocked()
		s.minds.mu.Unlock()
	}()
	return s.mindEnter(ctx, name)
}

func (s *Supervisor) mindEnter(ctx context.Context, name string) (url string, leave func(), ok bool) {
	s.minds.mu.Lock()
	woke := false
	for {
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
		if m, found := s.minds.m[name]; (found && m.Phase != "ended") || woke || !(s.minds.asks[name].Sleep || s.minds.asks[name].Turns) || s.minds.away {
			// (while the minds have given way, a call does not wake one: only the give-way's coming back lays them)
			break
		}
		// a sleeping mind: this call is the event that wakes it. Its door is set here, under the
		// lock, so every call that comes while it is laid waits there; a waking that fails is
		// tried once per call, never again in a loop.
		woke = true
		prio := priorityFrom(ctx)
		door := make(chan struct{})
		if s.minds.shaping == nil {
			s.minds.shaping = map[string]chan struct{}{}
		}
		s.minds.shaping[name] = door
		delete(s.minds.noRoom, name)
		go func() {
			t0 := time.Now()
			m, err := s.StartMind(WithPriority(context.Background(), prio), MindAsk{Name: name})
			if err != nil {
				s.logf("mind %s: not woken: %v", name, err)
				var me *MindError
				if errors.As(err, &me) && me.Code == "too_big" {
					s.minds.mu.Lock()
					if s.minds.noRoom == nil {
						s.minds.noRoom = map[string]*MindError{}
					}
					s.minds.noRoom[name] = me
					s.minds.mu.Unlock()
				}
			} else {
				s.logf("mind %s: woken by a call (%s in %.1f s)", name, m.Phase, time.Since(t0).Seconds())
			}
			s.minds.mu.Lock()
			if s.minds.shaping[name] == door {
				delete(s.minds.shaping, name)
			}
			s.minds.mu.Unlock()
			close(door)
		}()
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
		if once {
			s.minds.mu.Unlock()
			return
		}
		once = true
		m.InFlight--
		if m.InFlight == 0 && m.drained != nil {
			close(m.drained)
			m.drained = nil
		}
		rest := m.InFlight == 0 && m.ask.Sleep
		s.minds.lastUse[name] = time.Now()
		if m.InFlight == 0 {
			s.turnPokeLocked()
		}
		s.minds.mu.Unlock()
		if rest {
			go s.mindRest(name)
		}
	}, true
}

// MindHold keeps a sleeping mind up while an attach or a detach is answered (it is not a call in
// the air, so a re-forming does not wait on it); done lets go, and the mind may sleep.
func (s *Supervisor) MindHold(name string) (done func()) {
	s.minds.mu.Lock()
	m := s.minds.m[name]
	if m != nil {
		m.holding++
	}
	s.minds.mu.Unlock()
	return func() {
		if m == nil {
			return
		}
		s.minds.mu.Lock()
		m.holding--
		s.minds.mu.Unlock()
		s.mindRest(name)
	}
}

// mindRest puts a sleeping mind to sleep once its last holder has let go: no call in the air, no
// attach under way, no attachment open, no re-forming. Calls that come while it stops wait at its
// door and wake it again.
func (s *Supervisor) mindRest(name string) {
	defer s.roomEvent(false) // the mind idle: a ranged one looks to grow
	s.seats.mu.Lock()
	seats := 0
	if ms := s.seats.minds[name]; ms != nil {
		seats = len(ms.seats)
	}
	s.seats.mu.Unlock()
	s.minds.mu.Lock()
	m := s.minds.m[name]
	if seats > 0 || m == nil || !m.ask.Sleep || m.Phase != "ready" || m.InFlight > 0 || m.holding > 0 ||
		len(m.queue) > 0 || s.minds.shaping[name] != nil {
		s.minds.mu.Unlock()
		return
	}
	door := make(chan struct{})
	if s.minds.shaping == nil {
		s.minds.shaping = map[string]chan struct{}{}
	}
	s.minds.shaping[name] = door
	s.minds.mu.Unlock()
	t0 := time.Now()
	s.StopMind(name)
	s.logf("mind %s: asleep, its last holder let go (stopped in %.1f s)", name, time.Since(t0).Seconds())
	s.minds.mu.Lock()
	if s.minds.shaping[name] == door {
		delete(s.minds.shaping, name)
	}
	s.minds.mu.Unlock()
	close(door)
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
	return s.reformMind(name, in, "asked", false)
}

// ShapeNote is a mind's last re-forming, as GET /engine/v1/minds and the minds fact say it.
type ShapeNote struct {
	At      time.Time `json:"at"`
	From    [2]int    `json:"from"`
	To      [2]int    `json:"to"`
	Why     string    `json:"why"`
	Auto    bool      `json:"auto,omitempty"` // the engine chose it (a mind laid with "shape": "free")
	PutBack bool      `json:"put_back,omitempty"`
	TookS   float64   `json:"took_s"`
}

func (s *Supervisor) reformMind(name string, in ShapeAsk, why string, auto bool) (out Reshaped, err error) {
	t0, last := time.Now(), time.Now()
	out = Reshaped{To: [2]int{in.Slots, in.CtxPerSlot}, Saved: map[int]int{}}
	step := func(n string) {
		now := time.Now()
		out.Steps = append(out.Steps, Took{n, now.Sub(last).Seconds()})
		last = now
	}
	if in.Slots < 1 || (in.CtxPerSlot != 0 && in.CtxPerSlot < 256) {
		return out, &MindError{Status: 400, Code: "bad_request", Msg: "body must be {\"slots\": n >= 1} or {\"slots\": n >= 1, \"ctx_per_slot\": n >= 256}"}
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
	grow := auto && ask.autoFill() // the engine's growth of an auto-fill mind: keeps its ctx/slot ranges and picks the shape itself
	autoCtx := !grow && in.CtxPerSlot == 0
	if grow {
		next.Slots, next.SlotsMax, next.Ctx, next.CtxFloor = ask.Slots, ask.SlotsMax, ask.Ctx, ask.CtxFloor
	} else if autoCtx {
		// Caller asked for a specific slot count without fixing ctx_per_slot: pin slots and keep
		// (or enable) context auto-fill so the card fills to whatever context fits at in.Slots,
		// and continues auto-growing context as room frees.
		next.SlotsMax = 0
		next.Ctx, next.CtxFloor = ask.Ctx, ask.CtxFloor
		if !next.ranged() {
			next.CtxFloor = ctxStep
			if next.Ctx < 262144 {
				next.Ctx = 262144
			}
		}
	} else {
		next.CtxFloor = 0 // a shape asked explicitly with both slots and ctx lets go of auto-fill ranges
		next.SlotsMax = 0
	}
	if !laid || m.Phase != "ready" { // not running: its next laying takes the shape
		s.minds.asks[name] = next
		s.minds.mu.Unlock()
		out.Why = "the mind is not running: its next laying takes this shape"
		out.Kept = s.keepShape(name, next)
		out.Mind = Mind{Name: name, Path: ask.Path, Cards: ask.Cards, Phase: "stopped"}
		return out, nil
	}
	s.minds.mu.Unlock()
	// the fit before the stop: with the mind still up, the card's free memory plus what the mind
	// holds there must take the new shape, else it is refused without an outage
	fitCheck := next.FitAsk
	if autoCtx {
		fitCheck.Ctx, fitCheck.CtxFloor = next.CtxFloor, 0
	}
	if ans, ferr := s.Fit(context.Background(), fitCheck); ferr == nil && !grow {
		cf := ans.Across
		if len(ans.Alone) > 0 {
			cf = &ans.Alone[0]
		}
		if cf != nil && cf.Fits == "yes" && !autoCtx {
			pre := ans
			next.pre = &pre // it fits with the mind still up: not asked again after the stop
		}
		if cf != nil && cf.Fits != "yes" {
			held, _ := s.cfg.Measure(context.Background(), m.Pid)
			if len(m.Cards) != 1 || cf.NeedMiB > cf.FreeMiB+held {
				step("fit")
				out.PutBack, out.Why = true, fmt.Sprintf("the new shape does not fit, refused before the stop: needs %d MiB; free %d + the mind's own %d", cf.NeedMiB, cf.FreeMiB, held)
				out.Mind = m.Mind
				out.TookS = time.Since(t0).Seconds()
				s.noteShape(name, out, why, auto)
				return out, nil
			}
		}
	}
	step("fit")
	s.minds.mu.Lock()
	if s.minds.shaping[name] != nil || s.minds.m[name] != m || m.Phase != "ready" {
		s.minds.mu.Unlock()
		return out, &MindError{Status: 409, Code: "conflict", Msg: "the mind is being laid or re-formed already"}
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
	s.sendBackLocked(m) // calls waiting their turn wait for the new shape at the door instead
	s.minds.mu.Unlock()
	defer func() {
		s.minds.mu.Lock()
		out.Held = s.minds.held[name]
		delete(s.minds.shaping, name)
		s.minds.mu.Unlock()
		close(door)
	}()
	s.logf("mind %s: re-forming %d x %d -> %d x %d (%s)", name, out.From[0], out.From[1], in.Slots, in.CtxPerSlot, why)
	if drained != nil {
		select {
		case <-drained:
		// Clock: a named moment, the one the caller chose (drain_s): calls still in the air then are cut off.
		case <-time.After(time.Duration(out.DrainMax * float64(time.Second))):
			s.minds.mu.Lock()
			out.CutOff = m.InFlight
			s.minds.mu.Unlock()
		}
	}
	step("drain")
	if kvt := s.KVTierSettings(); !strings.EqualFold(kvt.Mode, "off") && kvt.ParkOnPressure {
		s.ParkMindIdleContexts(name, false)
	}
	out.Saved = s.saveMindSlots(m.Mind)
	step("save")
	s.minds.mu.Lock()
	delete(s.minds.m, name)
	s.minds.mu.Unlock()
	if m.proc != nil {
		m.proc.Stop(10 * time.Second) // the lifecycle's own grace before a kill
	}
	s.turnPoke()
	if in.Slots != out.From[0] { // attachments keep the slots that are still there
		s.resizeSeats(name, in.Slots)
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
		if !grow {
			out.Kept = s.keepShape(name, next)
		}
		if !auto { // a shape asked is the one a free mind drifts back to
			s.minds.mu.Lock()
			if s.minds.given == nil {
				s.minds.given = map[string][2]int{}
			}
			s.minds.given[name] = [2]int{in.Slots, in.CtxPerSlot}
			s.minds.mu.Unlock()
		}
	}
	out.Steps = append(out.Steps, got.Load...)
	out.TookS = time.Since(t0).Seconds()
	out.Mind = s.noteShape(name, out, why, auto)
	if out.Mind.Name == "" {
		out.Mind = got
	}
	s.logf("mind %s: re-formed to %d x %d in %.2fs (%s) %v", name, got.Shape.Slots, got.Shape.CtxPerSlot, out.TookS, why, out.Steps)
	return out, nil
}

// noteShape keeps a re-forming as the mind's last_shape and says it on the minds fact.
func (s *Supervisor) noteShape(name string, out Reshaped, why string, auto bool) Mind {
	n := &ShapeNote{At: time.Now(), From: out.From, To: out.To, Why: why, Auto: auto, PutBack: out.PutBack, TookS: out.TookS}
	if out.PutBack {
		n.Why = why + "; put back: " + out.Why
	}
	s.minds.mu.Lock()
	if s.minds.notes == nil {
		s.minds.notes = map[string]*ShapeNote{}
	}
	s.minds.notes[name] = n
	var m Mind
	if mr := s.minds.m[name]; mr != nil {
		mr.LastShape = n
		m = mr.Mind
	}
	s.minds.mu.Unlock()
	if m.Name != "" {
		s.say("minds", name, m)
	}
	return m
}

// resizeSeats keeps a mind's attachments across a change of its slot count: each keeps its slots
// that are still there (slot i stays slot i), one left with none ends (mind_reshaped), and kept
// names follow their slots.
func (s *Supervisor) resizeSeats(name string, n int) {
	r := &s.seats
	r.mu.Lock()
	ms := r.minds[name]
	if ms == nil { // no attachment yet: only the kept names follow
		r.mu.Unlock()
		kept := make([]string, n)
		copy(kept, s.keptNow(name))
		s.saveKept(name, kept)
		return
	}
	for id, seat := range ms.seats {
		var keep []int
		for _, e := range seat.slots {
			if e < n {
				keep = append(keep, e)
			}
		}
		if len(keep) == 0 {
			s.leaveSeatLocked(ms, id, "mind_reshaped")
			continue
		}
		seat.slots = keep
	}
	owner, kept := make([]string, n), make([]string, n)
	copy(owner, ms.owner)
	copy(kept, ms.kept)
	ms.owner, ms.kept = owner, kept
	r.mu.Unlock()
	s.saveKept(name, kept)
}

// keptNow is a mind's kept names as saved.
func (s *Supervisor) keptNow(name string) []string {
	var kept []string
	if b, err := os.ReadFile(filepath.Join(s.mindSlots(name), keptFile)); err == nil {
		json.Unmarshal(b, &kept)
	}
	return kept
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
			if a.autoSlots() {
				if a.Slots == 1 && a.SlotsMax == defaultAutoSlotsMax {
					e["slots"] = "auto"
				} else {
					e["slots"] = map[string]int{"floor": a.Slots, "max": a.SlotsMax}
				}
			}
			if a.ranged() {
				e["ctx_per_slot"] = map[string]int{"max": a.Ctx, "floor": a.CtxFloor}
			}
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
