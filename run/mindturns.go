package run

import (
	"context"
	"sort"
	"time"
)

// Minds take turns (docs/ENGINE.md section 7m): a mind asked with turns is laid through one gate
// per engine. When its cards lack the room, the least recently used turns-mind that shares a
// card with it is put to sleep (its slots saved, as StopMind does) and the called one is laid;
// the sleeper wakes at its next call and takes its turn the same way. A mind with calls in the
// air drains first: its door is held, so calls that come meanwhile wait there. The calls waiting
// for a turn go by priority (X-Easy-Priority, the lowest first), then by arrival.

type prioKey struct{}

// WithPriority makes ctx carry a call's priority (PriorityOf its header) to the door, where a
// call that wakes a mind takes its turn by it.
func WithPriority(ctx context.Context, prio int) context.Context {
	return context.WithValue(ctx, prioKey{}, prio)
}

func priorityFrom(ctx context.Context) int {
	p, _ := ctx.Value(prioKey{}).(int)
	return p
}

// turnDrain is how long a victim's calls in the air are waited on before it is stopped anyway
// (the re-forming's default, ShapeAsk.DrainS).
const turnDrain = 120 * time.Second

type turnWaiter struct{ prio, seq int }

// turnState is the gate: every field is guarded by mindReg.mu.
type turnState struct {
	waiters  []*turnWaiter // a turns-mind being laid, by priority then arrival
	swapping *turnWaiter   // the one that has the room: no other lays until it is through
	changed  chan struct{} // closed on any change a waiter may be waiting on
	doors    map[string]chan struct{}
	seq      int
}

// turnPokeLocked wakes the waiters to look again.
func (s *Supervisor) turnPokeLocked() {
	if t := &s.minds.turn; t.changed != nil {
		close(t.changed)
		t.changed = nil
	}
}

func (s *Supervisor) turnPoke() {
	s.minds.mu.Lock()
	s.turnPokeLocked()
	s.minds.mu.Unlock()
}

func fitOf(ans FitAnswer) *CardFit {
	cf := ans.Across
	if len(ans.Alone) > 0 {
		cf = &ans.Alone[0]
	}
	return cf
}

// turnVictimLocked picks the turns-mind to put to sleep for a mind on cards: of those sharing a
// card, an idle one before a busy one, the least recently used first. flux is true when one is
// being laid or stopped (its end is the event to look again on).
func (s *Supervisor) turnVictimLocked(self string, cards []int) (v *mindRun, flux bool) {
	mr := &s.minds
	var best *mindRun
	for name, m := range mr.m {
		if name == self || !m.ask.Turns || !sharesCard(m.Cards, cards) {
			continue
		}
		claimed := mr.turn.doors[name] != nil
		if m.Phase != "ready" || (!claimed && (mr.shaping[name] != nil || mr.waiting[name] > 0)) {
			flux = true
			continue
		}
		if best == nil {
			best = m
			continue
		}
		bi, mi := best.InFlight == 0 && best.holding == 0, m.InFlight == 0 && m.holding == 0
		if (mi && !bi) || (mi == bi && mr.lastUse[name].Before(mr.lastUse[best.Name])) {
			best = m
		}
	}
	return best, flux
}

func sharesCard(a, b []int) bool {
	for _, x := range a {
		for _, y := range b {
			if x == y {
				return true
			}
		}
	}
	return false
}

// takeTurn is the fit step of a turns-mind: it waits its turn at the gate, then fits; where the
// room is short it puts victims to sleep one by one, fitting again after each, until it fits or no
// victim is left (the answer then says no, as for any mind). done lets the gate go; the caller
// calls it once the mind is laid or has failed, so no other turn takes the room before.
func (s *Supervisor) takeTurn(ctx context.Context, a MindAsk) (ans FitAnswer, done func(), err error) {
	mr := &s.minds
	t := &mr.turn
	w := &turnWaiter{prio: priorityFrom(ctx)}
	mr.mu.Lock()
	t.seq++
	w.seq = t.seq
	t.waiters = append(t.waiters, w)
	sort.SliceStable(t.waiters, func(i, j int) bool { return t.waiters[i].prio < t.waiters[j].prio })
	s.turnPokeLocked()
	var once bool
	done = func() {
		mr.mu.Lock()
		if once {
			mr.mu.Unlock()
			return
		}
		once = true
		for i, x := range t.waiters {
			if x == w {
				t.waiters = append(t.waiters[:i], t.waiters[i+1:]...)
				break
			}
		}
		if t.swapping == w {
			t.swapping = nil
		}
		for n, d := range t.doors { // the sleepers' doors open: their held calls wake them in their turn
			if _, up := mr.m[n]; !up || len(t.waiters) == 0 {
				delete(t.doors, n)
				if mr.shaping[n] == d {
					delete(mr.shaping, n)
				}
				close(d)
			}
		}
		s.turnPokeLocked()
		idleAfterSwap := len(t.waiters) == 0 && t.swapping == nil
		mr.mu.Unlock()
		if idleAfterSwap {
			s.roomEvent(false)
		}
	}
	var drainBy <-chan time.Time
	cut := false
	wait := func(extra <-chan time.Time) bool {
		if t.changed == nil {
			t.changed = make(chan struct{})
		}
		ch := t.changed
		mr.mu.Unlock()
		select {
		case <-ch:
		case <-extra:
			cut = true
		case <-ctx.Done():
		}
		mr.mu.Lock()
		return ctx.Err() == nil
	}
	for {
		// Once a waiter holds the swap gate (t.swapping == w), it owns the room
		// until done() releases it; never yield mid-swap to a higher-priority
		// newcomer sorting into t.waiters[0], or both deadlock permanently.
		if (t.swapping != nil && t.swapping != w) || (t.swapping == nil && t.waiters[0] != w) {
			if !wait(nil) {
				mr.mu.Unlock()
				return ans, done, ctx.Err()
			}
			continue
		}
		mr.mu.Unlock()
		ans, err = s.Fit(ctx, a.FitAsk)
		mr.mu.Lock()
		if err != nil {
			mr.mu.Unlock()
			return ans, done, err
		}
		if cf := fitOf(ans); cf != nil && cf.Fits == "yes" {
			t.swapping = w
			mr.mu.Unlock()
			return ans, done, nil
		}
		v, flux := s.turnVictimLocked(a.Name, a.Cards)
		if v == nil {
			if !flux {
				mr.mu.Unlock()
				return ans, done, nil
			}
			if !wait(nil) {
				mr.mu.Unlock()
				return ans, done, ctx.Err()
			}
			continue
		}
		if t.doors == nil {
			t.doors = map[string]chan struct{}{}
		}
		if t.doors[v.Name] == nil { // calls that come to the victim now wait at its door
			door := make(chan struct{})
			t.doors[v.Name] = door
			mr.shaping[v.Name] = door
			drainBy, cut = time.After(turnDrain), false // Clock: the limit on waiting for its calls in the air
		}
		if v.InFlight > 0 && !cut {
			if !wait(drainBy) {
				mr.mu.Unlock()
				return ans, done, ctx.Err()
			}
			continue
		}
		t.swapping = w
		mr.mu.Unlock()
		t0 := time.Now()
		s.StopMind(v.Name)
		s.logf("mind %s: asleep for %s's turn (stopped in %.1f s)", v.Name, a.Name, time.Since(t0).Seconds())
		mr.mu.Lock()
	}
}
