package run

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

// Attachments on a mind: a client asks a mind for slots of its own (POST
// /minds/<name>/engine/v1/attach, the engine's own attach body and answer), numbers them from 0
// in its calls (id_slot), and the engine sends each call to the mind's slot it stands for. A slot
// is kept for the client that held it last (by its name, the attachment key), so a client that
// comes back finds its own context: a new client takes a slot nobody keeps, and another client's
// kept slot only when none is left, which its first call's miss then says. The kept names are
// saved beside the mind's saved contexts, so they hold across a restart as the contexts do.

// mindSeat is one attachment on a mind.
type mindSeat struct {
	id, key, identity string
	want, min, asked  int
	slots             []int
	holds             int           // held answers open on it; the last one's close is its leave
	done              chan struct{} // closed when it ends
	word              string        // why it ended
}

type mindSeats struct {
	owner []string // slot -> the attachment id holding it ("" vacant)
	kept  []string // slot -> the key that held it last ("" none)
	seats map[string]*mindSeat
}

type seatReg struct {
	mu    sync.Mutex
	minds map[string]*mindSeats
	seq   int
}

// keptFile is the kept names' file in a mind's saved contexts folder.
const keptFile = "kept.json"

// seatsLocked is the seats of a mind of n slots, the kept names read from slots dir at first.
func (s *Supervisor) seatsLocked(mind string, n int) *mindSeats {
	r := &s.seats
	if r.minds == nil {
		r.minds = map[string]*mindSeats{}
	}
	ms := r.minds[mind]
	if ms == nil || len(ms.owner) != n {
		ms = &mindSeats{owner: make([]string, n), kept: make([]string, n), seats: map[string]*mindSeat{}}
		var kept []string
		if b, err := os.ReadFile(filepath.Join(s.mindSlots(mind), keptFile)); err == nil && json.Unmarshal(b, &kept) == nil && len(kept) == n {
			copy(ms.kept, kept)
		}
		r.minds[mind] = ms
	}
	return ms
}

// saveKept writes a mind's kept names beside its saved contexts.
func (s *Supervisor) saveKept(mind string, kept []string) {
	b, _ := json.Marshal(kept)
	dir := s.mindSlots(mind)
	if os.MkdirAll(dir, 0o755) == nil {
		os.WriteFile(filepath.Join(dir, keptFile), b, 0o644)
	}
}

// MindAttach gives a client slots of mind's own: name is its key, want and min its profile's slots
// and min_slots, floor its least context. The answer is the engine's attach view; end is closed
// when the attachment ends, word saying why (detached, mind_stopped).
func (s *Supervisor) MindAttach(mind, name, identity string, local bool, prof Profile) (AttachView, <-chan struct{}, func() string, *ClientError) {
	s.minds.mu.Lock()
	mr := s.minds.m[mind]
	var m Mind
	if mr != nil {
		m = mr.Mind
	}
	s.minds.mu.Unlock()
	if mr == nil || m.Phase != "ready" {
		return AttachView{}, nil, nil, cerr(503, "mind_not_ready", "mind %s is not laid and ready (POST /engine/v1/minds {\"name\": %q})", mind, mind)
	}
	prof.defaults()
	if prof.CtxPerSlot.Floor > 0 && m.Shape.CtxPerSlot < prof.CtxPerSlot.Floor {
		return AttachView{}, nil, nil, cerr(503, "no_room", "mind %s has %d tokens a slot, under the floor %d", mind, m.Shape.CtxPerSlot, prof.CtxPerSlot.Floor)
	}
	key := strings.TrimSpace(name)
	if key == "" {
		key = identity
	}
	r := &s.seats
	r.mu.Lock()
	ms := s.seatsLocked(mind, m.Shape.Slots)
	// the same name again from the same caller is the same attachment (as the engine's own attach)
	for _, o := range ms.seats {
		if o.key == key && o.identity == identity {
			o.holds++
			v := s.seatViewLocked(mind, m, o, name, local)
			r.mu.Unlock()
			return v, o.done, func() string { return o.word }, nil
		}
	}
	var pick []int
	took := map[int]string{}
	for pass := 0; pass < 3 && len(pick) < prof.Slots; pass++ {
		for e := range ms.owner {
			if len(pick) == prof.Slots {
				break
			}
			if ms.owner[e] != "" {
				continue
			}
			k := ms.kept[e]
			if (pass == 0 && k == key) || (pass == 1 && k == "") || (pass == 2 && k != "" && k != key) {
				pick = append(pick, e)
				if pass == 2 {
					took[e] = k
				}
			}
		}
	}
	shared := map[int]string{}
	if len(pick) < prof.MinSlots {
		// none free: it shares held slots (the least shared first) rather than wait; its calls and
		// the holder's then take turns in one slot's cache, as every call did before attachments
		use := map[int]int{}
		for _, o := range ms.seats {
			for _, e := range o.slots {
				use[e]++
			}
		}
		for len(pick) < prof.MinSlots {
			best := -1
			for e := range ms.owner {
				if !slices.Contains(pick, e) && (best < 0 || use[e] < use[best]) {
					best = e
				}
			}
			if best < 0 {
				break
			}
			pick = append(pick, best)
			if o := ms.seats[ms.owner[best]]; o != nil {
				shared[best] = o.key
			}
		}
	}
	if len(pick) == 0 {
		r.mu.Unlock()
		return AttachView{}, nil, nil, cerr(503, "no_room", "mind %s has no slots", mind)
	}
	r.seq++
	id := fmt.Sprintf("m%d-%s", r.seq, mind)
	seat := &mindSeat{id: id, key: key, identity: identity, want: prof.Slots, min: prof.MinSlots, asked: prof.CtxPerSlot.Max, slots: pick, holds: 1, done: make(chan struct{})}
	ms.seats[id] = seat
	for _, e := range pick {
		if _, ok := shared[e]; !ok {
			ms.owner[e], ms.kept[e] = id, key
		}
	}
	kept := append([]string{}, ms.kept...)
	r.mu.Unlock()
	s.saveKept(mind, kept)
	client := healthKey(identity, key)
	for e, with := range shared {
		s.logf("mind %s: %s shares slot %d with %s: no free slot", mind, client, e, with)
	}
	for e, from := range took {
		why := fmt.Sprintf("slot %d taken from client %s: no free slot", e, from)
		s.logf("mind %s: %s %s", mind, client, why)
		s.healthTaken(mind, e, why)
	}
	s.logf("mind %s: %s attached as %s, slots %v of %d wanted", mind, client, id, pick, prof.Slots)
	r.mu.Lock()
	v := s.seatViewLocked(mind, m, seat, name, local)
	r.mu.Unlock()
	return v, seat.done, func() string { return seat.word }, nil
}

// seatViewLocked is an attachment on a mind as the engine's attach view says it.
func (s *Supervisor) seatViewLocked(mind string, m Mind, o *mindSeat, name string, local bool) AttachView {
	first := o.slots[0]
	v := AttachView{Status: "attached", Attachment: o.id, Name: name, Key: o.key, ClientID: o.identity, Local: local, Presence: "hold",
		Slots: SlotsView{Want: o.want, Min: o.min, Given: len(o.slots), First: &first},
		Ctx:   CtxView{Asked: o.asked, Given: m.Shape.CtxPerSlot},
		Model: &ModelView{Selected: m.Name, Usable: true}}
	if len(o.slots) < o.want {
		v.Slots.Why = fmt.Sprintf("mind %s has %d slots and %d were free", mind, m.Shape.Slots, len(o.slots))
	}
	ms := s.seats.minds[mind]
	for _, e := range o.slots {
		if ms != nil && ms.owner[e] != o.id {
			if h := ms.seats[ms.owner[e]]; h != nil {
				v.Slots.Why = fmt.Sprintf("slot %d shared with %s: no free slot", e, h.key)
			}
		}
	}
	return v
}

// healthKey is who a mind's attachment is counted as in cache health: the caller and its name.
func healthKey(identity, key string) string {
	if key == "" || key == identity {
		return identity
	}
	return identity + "/" + key
}

func (s *Supervisor) leaveSeatLocked(ms *mindSeats, id, word string) {
	seat := ms.seats[id]
	if seat == nil {
		return
	}
	delete(ms.seats, id)
	for e, o := range ms.owner {
		if o != id {
			continue
		}
		ms.owner[e] = "" // still kept for its key, unless another attachment shares it
		for _, other := range ms.seats {
			if slices.Contains(other.slots, e) {
				ms.owner[e], ms.kept[e] = other.id, other.key
			}
		}
	}
	seat.word = word
	close(seat.done)
}

// MindLeave ends an attachment on a mind (DELETE; held: one of its held answers closed, the last
// one ends it); identity must be the one that made it, unless the caller is local.
func (s *Supervisor) MindLeave(mind, id, identity string, local, held bool) *ClientError {
	r := &s.seats
	r.mu.Lock()
	defer r.mu.Unlock()
	ms := r.minds[mind]
	if ms == nil || ms.seats[id] == nil {
		return cerr(404, "attachment_unknown", "no attachment %s on mind %s", id, mind)
	}
	if !local && ms.seats[id].identity != identity {
		return cerr(403, "not_yours", "attachment %s is another client's", id)
	}
	if held {
		if ms.seats[id].holds--; ms.seats[id].holds > 0 {
			return nil
		}
	}
	s.leaveSeatLocked(ms, id, "detached")
	return nil
}

// MindSeat is the mind's slot a call of attachment id names as its slot n (-1: it named none, its
// first); client is who it is counted as. ok false: the id is not an attachment of this mind.
func (s *Supervisor) MindSeat(mind, id string, n int) (slot int, client string, ok bool, ce *ClientError) {
	r := &s.seats
	r.mu.Lock()
	defer r.mu.Unlock()
	ms := r.minds[mind]
	if ms == nil || ms.seats[id] == nil {
		return -1, "", false, nil
	}
	seat := ms.seats[id]
	if n < 0 {
		n = 0
	}
	if n >= len(seat.slots) && seat.want > len(seat.slots) && n < seat.want {
		n %= len(seat.slots) // a re-forming took slots it had: its calls share the ones it keeps
	}
	if n >= len(seat.slots) {
		return -1, "", true, cerr(400, "slot_out_of_range", "attachment %s has %d slots (0 to %d); id_slot %d", id, len(seat.slots), len(seat.slots)-1, n)
	}
	return seat.slots[n], healthKey(seat.identity, seat.key), true, nil
}

// endSeats ends every attachment on a mind that stops, its kept names saved.
func (s *Supervisor) endSeats(mind string) {
	r := &s.seats
	r.mu.Lock()
	ms := r.minds[mind]
	if ms == nil {
		r.mu.Unlock()
		return
	}
	for id := range ms.seats {
		s.leaveSeatLocked(ms, id, "mind_stopped")
	}
	kept := append([]string{}, ms.kept...)
	r.mu.Unlock()
	s.saveKept(mind, kept)
}
