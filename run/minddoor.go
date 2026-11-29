package run

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"
)

// The door's order (docs/ENGINE.md section 7o). A completion to a mind is admitted to its server
// at most one a slot; the rest wait at the door, the lowest X-Easy-Priority first (none: 0), then
// the first come. A saved slot being read again after a re-forming holds a slot only until a call
// wants it: a call naming that slot, or any call when no slot is free, cancels the reading. A mind
// laid with "shape": "free" is re-formed by the engine itself from what waits (autoShape).

type doorWaiter struct {
	prio, seq int
	in        chan bool // true: admitted; false: the mind is re-formed, go back to the door
}

// PriorityHeader orders the calls waiting at a mind's door: lower first.
const PriorityHeader = "X-Easy-Priority"

// MindAdmit waits for a completion's turn at a mind's server. slot is the server slot it names
// (-1: none). again is true when the mind began re-forming while it waited: the caller leaves and
// comes back through MindEnter. release is called when the call has landed.
func (s *Supervisor) MindAdmit(ctx context.Context, name string, prio, slot int) (release func(), again, ok bool) {
	s.minds.mu.Lock()
	mr := s.minds.m[name]
	if mr == nil || mr.Phase != "ready" {
		s.minds.mu.Unlock()
		return nil, true, false
	}
	if c := mr.rereads[slot]; c != nil { // the slot it names gives way to it
		c()
		delete(mr.rereads, slot)
	}
	var w *doorWaiter
	if mr.running < mr.Shape.Slots && len(mr.queue) == 0 {
		s.admitLocked(mr)
	} else {
		s.minds.seq++
		w = &doorWaiter{prio: prio, seq: s.minds.seq, in: make(chan bool, 1)}
		mr.queue = append(mr.queue, w)
		sort.SliceStable(mr.queue, func(i, j int) bool {
			if mr.queue[i].prio != mr.queue[j].prio {
				return mr.queue[i].prio < mr.queue[j].prio
			}
			return mr.queue[i].seq < mr.queue[j].seq
		})
		mr.Held = len(mr.queue)
		s.narrowLocked(mr)
	}
	s.minds.mu.Unlock()
	if w != nil {
		select {
		case in := <-w.in:
			if !in {
				return nil, true, true
			}
		case <-ctx.Done():
			s.minds.mu.Lock()
			for i, x := range mr.queue {
				if x == w {
					mr.queue = append(mr.queue[:i], mr.queue[i+1:]...)
					break
				}
			}
			mr.Held = len(mr.queue)
			select {
			case in := <-w.in: // admitted as it left: give the turn on
				if in {
					mr.running--
					s.admitNextLocked(mr)
				}
			default:
			}
			s.minds.mu.Unlock()
			return nil, false, false
		}
	}
	var done bool
	return func() {
		s.minds.mu.Lock()
		defer s.minds.mu.Unlock()
		if done {
			return
		}
		done = true
		mr.running--
		mr.landed++
		s.admitNextLocked(mr)
		if mr.landed <= 8 || mr.landed%64 == 0 { // what calls add to its card memory, read again
			s.remeasureLocked(mr)
		}
	}, false, true
}

// admitLocked lets one call into the server: a slot being read again gives way if none is free.
func (s *Supervisor) admitLocked(mr *mindRun) {
	mr.running++
	if mr.running+len(mr.rereads) > mr.Shape.Slots {
		for i, c := range mr.rereads {
			c()
			delete(mr.rereads, i)
			break
		}
	}
}

func (s *Supervisor) admitNextLocked(mr *mindRun) {
	for mr.running < mr.Shape.Slots && len(mr.queue) > 0 {
		w := mr.queue[0]
		mr.queue = mr.queue[1:]
		s.admitLocked(mr)
		w.in <- true
	}
	mr.Held = len(mr.queue)
}

// sendBackLocked sends every waiting call back to the door, for a re-forming: they wait for the
// mind in its new shape, not behind the calls the old one is finishing.
func (s *Supervisor) sendBackLocked(mr *mindRun) {
	for _, w := range mr.queue {
		w.in <- false
	}
	mr.queue, mr.Held = nil, 0
}

// rereadSlots reads saved slots again into a mind laid in another count of slots, one at a time in
// the background; each gives way to a call (MindAdmit), and a slot a call already took is passed.
func (s *Supervisor) rereadSlots(mr *mindRun, url string, refill map[int][]int32) {
	ids := make([]int, 0, len(refill))
	for i := range refill {
		ids = append(ids, i)
	}
	sort.Ints(ids)
	for _, i := range ids {
		t := refill[i]
		busy := false
		for _, sl := range slotsNow(url) {
			busy = busy || (sl.ID == i && sl.Busy)
		}
		s.minds.mu.Lock()
		if mr.Phase != "ready" || s.minds.m[mr.Name] != mr {
			s.minds.mu.Unlock()
			return
		}
		if busy || mr.running >= mr.Shape.Slots {
			s.minds.mu.Unlock()
			s.logf("mind %s: slot %d not read again: a call has it", mr.Name, i)
			continue
		}
		ctx, cancel := context.WithCancel(s.root)
		if mr.rereads == nil {
			mr.rereads = map[int]context.CancelFunc{}
		}
		mr.rereads[i] = cancel
		s.minds.mu.Unlock()
		t0 := time.Now()
		body, _ := json.Marshal(map[string]any{"prompt": t, "n_predict": 1, "id_slot": i, "cache_prompt": true})
		req, _ := http.NewRequestWithContext(ctx, "POST", url+"/completion", strings.NewReader(string(body)))
		req.Header.Set("Content-Type", "application/json")
		// Clock: a timeout on one call (the server's own, on this machine); a long slot reads a while.
		c := &http.Client{Timeout: 10 * time.Minute}
		r, err := c.Do(req)
		if err == nil {
			r.Body.Close()
		}
		s.minds.mu.Lock()
		delete(mr.rereads, i)
		s.minds.mu.Unlock()
		cancel()
		if err != nil {
			s.logf("mind %s: slot %d not read again (%d tokens, %.2fs): %v", mr.Name, i, len(t), time.Since(t0).Seconds(), err)
			continue
		}
		s.logf("mind %s: slot %d read again (%d tokens) in %.2fs: %s", mr.Name, i, len(t), time.Since(t0).Seconds(), r.Status)
	}
}

// remeasureLocked reads a mind's card memory again after a call landed, and keeps the highest in
// the book (with what calls added over the reading at ready), so a fit is honest about call time.
func (s *Supervisor) remeasureLocked(mr *mindRun) {
	if mr.measured || mr.gpu == "" || len(mr.Cards) != 1 {
		return
	}
	mr.measured = true
	m, seed, gpu, ready := mr.Mind, mr.seed, mr.gpu, mr.readyMiB
	go func() {
		mib, err := s.cfg.Measure(s.root, m.Pid)
		key := s.mindKey(m.Path, gpu)
		s.minds.mu.Lock()
		mr.measured = false
		if err == nil {
			mr.peakMiB = max(mr.peakMiB, mib)
		}
		if err != nil || mib <= mr.recorded { // no more than the book has already
			s.minds.mu.Unlock()
			return
		}
		mr.recorded = mib
		if s.minds.growth == nil {
			s.minds.growth = map[string]int{}
		}
		if g := mib - ready; ready > 0 && g > s.minds.growth[key] {
			s.minds.growth[key] = g
		}
		s.minds.mu.Unlock()
		s.calibrateAt(m, seed, key, gpu, mib, "after a call")
	}()
}

// headroom is the room a slot keeps over the widest prompt it is shaped for.
func headroom(n int) int { return max(n/4, 2048) }

// narrowLocked: a free mind with as many calls waiting as it has slots, every slot busy, and at
// least a slot's worth of calls landed since it was laid, is re-formed to twice the slots of half
// the room, while the widest prompt it holds still fits half a slot with head room.
func (s *Supervisor) narrowLocked(mr *mindRun) {
	if mr.ask.Shape != "free" || len(mr.queue) < mr.Shape.Slots || mr.landed < mr.Shape.Slots || s.minds.shaping[mr.Name] != nil {
		return
	}
	slots := mr.Shape.Slots * 2
	if slots > 16 {
		return
	}
	ctx := (mr.Shape.Slots * mr.Shape.CtxPerSlot / slots) / 256 * 256
	widest := s.widestPrompt(mr.Name)
	if ctx < widest+headroom(widest) {
		return
	}
	if mr.autoing {
		return
	}
	mr.autoing = true
	why := fmt.Sprintf("%d calls waiting with all %d slots busy; the widest prompt held is %d tokens", len(mr.queue), mr.Shape.Slots, widest)
	go func() {
		s.autoShape(mr.Name, slots, ctx, why)
		s.minds.mu.Lock()
		mr.autoing = false
		s.minds.mu.Unlock()
	}()
}

// Widen is a call that needs more room than a slot of a free mind has: the mind is re-formed to
// the most slots that each hold it with head room (the same room in all), and the call is sent
// again. false: the mind is fixed, or no shape of its room holds it.
func (s *Supervisor) Widen(name string, need int) bool {
	s.minds.mu.Lock()
	mr := s.minds.m[name]
	if mr == nil || mr.ask.Shape != "free" {
		s.minds.mu.Unlock()
		return false
	}
	total := mr.Shape.Slots * mr.Shape.CtxPerSlot
	slots := total / (need + headroom(need))
	if slots < 1 || slots >= mr.Shape.Slots {
		s.minds.mu.Unlock()
		return false
	}
	ctx := (total / slots) / 256 * 256
	why := fmt.Sprintf("a call of %d tokens needs more than a slot of %d", need, mr.Shape.CtxPerSlot)
	s.minds.mu.Unlock()
	r, err := s.autoShape(name, slots, ctx, why)
	return err == nil && !r.PutBack
}

// widestPrompt is the widest prompt a mind's slots held at their last calls (cache health).
func (s *Supervisor) widestPrompt(name string) int {
	h := &s.health
	h.mu.Lock()
	defer h.mu.Unlock()
	w := 0
	if mc := h.minds[name]; mc != nil {
		for _, f := range mc.Slots {
			w = max(w, f.LastPrompt)
		}
		for _, h := range mc.held { // what was laid back, before any call
			w = max(w, h.tokens)
		}
	}
	return w
}

// autoShape is a re-forming the engine chose: said in its log and on the minds fact (last_shape).
func (s *Supervisor) autoShape(name string, slots, ctx int, why string) (Reshaped, error) {
	s.logf("mind %s: the engine re-forms it to %d x %d: %s", name, slots, ctx, why)
	return s.reformMind(name, ShapeAsk{Slots: slots, CtxPerSlot: ctx}, why, true)
}

// priorityOf reads X-Easy-Priority (none or not a number: 0).
func PriorityOf(h http.Header) int {
	n, _ := strconv.Atoi(strings.TrimSpace(h.Get(PriorityHeader)))
	return n
}
