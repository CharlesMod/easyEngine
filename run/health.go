package run

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Cache health: what each completion read from the prompt cache, against what it could have read.
//
// llama-server says of every completion how many prompt tokens it took from the slot's cache
// (timings.cache_n) and how many it read fresh (timings.prompt_n). A client that sends the same
// conversation again, longer, should find nearly all of it cached; when it does not, something
// lost the cache (another client used the slot, a saved context was not laid back, the shape
// changed) or the client changed its prompt at the front. The engine counts every call per mind
// (the main model is "main"), per client and per slot, and calls one a miss when its reuse is
// under the floor with more than a few fresh tokens, and there was something to reuse.
//
// reuse = cache_n / min(this prompt, what the slot held after its last call for that client).

// HealthDefaults are the miss floor and the fresh tokens a call must read before it can be a miss.
const (
	DefaultMissFloor = 0.5
	DefaultMissFresh = 256
	keptMisses       = 20
)

// HealthFigures are the counts of one mind, one client or one slot.
type HealthFigures struct {
	Calls  int `json:"calls"`
	Cached int `json:"cached"` // prompt tokens read from the cache, all calls
	Fresh  int `json:"fresh"`  // prompt tokens read fresh, all calls
	// Cold is the calls that had nothing to reuse (the first on a slot since the mind was laid,
	// with nothing saved laid back); they are never misses.
	Cold       int     `json:"cold"`
	Misses     int     `json:"misses"`
	LastPrompt int     `json:"last_prompt"` // the last call's whole prompt (cached + fresh)
	Reuse      float64 `json:"reuse"`       // cached over cached + fresh, all calls
}

func (f *HealthFigures) add(cached, fresh int, cold, miss bool) {
	f.Calls++
	f.Cached += cached
	f.Fresh += fresh
	f.LastPrompt = cached + fresh
	if cold {
		f.Cold++
	}
	if miss {
		f.Misses++
	}
	if t := f.Cached + f.Fresh; t > 0 {
		f.Reuse = float64(f.Cached) / float64(t)
	}
}

// CacheMiss is one miss, as the log, the cache.miss happening and GET /engine/v1/health say it.
type CacheMiss struct {
	At     time.Time `json:"at"`
	Mind   string    `json:"mind"`
	Client string    `json:"client"`
	Slot   int       `json:"slot"` // -1: the call named no slot (id_slot)
	Prompt int       `json:"prompt"`
	Cached int       `json:"cached"`
	Fresh  int       `json:"fresh"`
	// Could is what the call could have read from the cache: the smaller of its prompt and what
	// the slot held after its last call.
	Could int     `json:"could"`
	Reuse float64 `json:"reuse"`
	Why   string  `json:"why"`
}

// MindHealth is one mind's figures.
type MindHealth struct {
	HealthFigures
	Laid    time.Time                 `json:"laid"` // since when these slots are counted
	Clients map[string]*HealthFigures `json:"clients"`
	Slots   map[string]*HealthFigures `json:"slots"`
}

// Health is GET /engine/v1/health.
type Health struct {
	Floor  float64                `json:"miss_floor"`
	Fresh  int                    `json:"miss_fresh"`
	Minds  map[string]*MindHealth `json:"minds"`
	Misses []CacheMiss            `json:"misses"` // the last few, oldest first
}

// slotHeld is what the engine knows a slot holds.
type slotHeld struct {
	client string // who used it last ("" none since laid)
	tokens int    // what it held after its last call, or what was laid back into it
	// lost is why a context that should be there is not (a restore failed, a shape changed);
	// the next call on the slot is weighed against its whole prompt and given this why.
	lost string
	// taken is why the slot's next caller found another client's context there (its own
	// attachment took the slot from that client: no free slot), said on its miss.
	taken string
}

type mindCache struct {
	MindHealth
	held       map[string]*slotHeld // by slot number, or "?<client>" for a call that names none
	lastClient string
}

type healthReg struct {
	mu     sync.Mutex
	minds  map[string]*mindCache
	misses []CacheMiss
}

func (s *Supervisor) missFloor() float64 {
	if s.cfg.MissFloor > 0 {
		return s.cfg.MissFloor
	}
	return DefaultMissFloor
}

func (s *Supervisor) missFresh() int {
	if s.cfg.MissFresh > 0 {
		return s.cfg.MissFresh
	}
	return DefaultMissFresh
}

// healthLaid starts a mind's count afresh: its server is new, its slots hold only what was laid
// back (held: slot -> tokens) or nothing; lost: slot -> why a saved context is not there.
func (s *Supervisor) healthLaid(mind string, held map[int]int, lost map[int]string) {
	h := &s.health
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.minds == nil {
		h.minds = map[string]*mindCache{}
	}
	mc := &mindCache{MindHealth: MindHealth{Laid: s.cfg.Now(), Clients: map[string]*HealthFigures{}, Slots: map[string]*HealthFigures{}},
		held: map[string]*slotHeld{}}
	for i, n := range held {
		mc.held[fmt.Sprint(i)] = &slotHeld{tokens: n}
	}
	for i, why := range lost {
		mc.held[fmt.Sprint(i)] = &slotHeld{lost: why}
	}
	h.minds[mind] = mc
}

// healthTaken notes why slot of mind holds another client's context for its next caller.
func (s *Supervisor) healthTaken(mind string, slot int, why string) {
	h := &s.health
	h.mu.Lock()
	defer h.mu.Unlock()
	if mc := h.minds[mind]; mc != nil {
		if sh := mc.held[fmt.Sprint(slot)]; sh != nil {
			sh.taken = why
		}
	}
}

// HealthCall counts one completion of mind (the main model is "main") for client on slot (-1:
// the call named none): cached prompt tokens read from the cache, fresh read anew, predicted
// generated. A miss is logged and said as cache.miss.
func (s *Supervisor) HealthCall(mind, client string, slot, cached, fresh, predicted int) {
	h := &s.health
	h.mu.Lock()
	if h.minds == nil {
		h.minds = map[string]*mindCache{}
	}
	mc := h.minds[mind]
	if mc == nil { // a mind counted before its lay was seen (the main model's first call)
		mc = &mindCache{MindHealth: MindHealth{Laid: s.cfg.Now(), Clients: map[string]*HealthFigures{}, Slots: map[string]*HealthFigures{}},
			held: map[string]*slotHeld{}}
		h.minds[mind] = mc
	}
	key := fmt.Sprint(slot)
	if slot < 0 {
		key = "?" + client
	}
	sh := mc.held[key]
	if sh == nil && slot < 0 {
		// a client's first call that names no slot: the server puts it where its prompt is best
		// matched, so a context laid back and not yet used is what it could have read
		for k, o := range mc.held {
			if strings.HasPrefix(k, "?") || o.client != "" || (o.tokens == 0 && o.lost == "") {
				continue
			}
			if sh == nil || o.tokens > sh.tokens {
				sh = o
			}
		}
		if sh != nil {
			taken := *sh
			sh.client = client // taken: another client's first call does not count it again
			sh = &taken
			mc.held[key] = sh
		}
	}
	if sh == nil {
		sh = &slotHeld{}
		mc.held[key] = sh
	}
	prompt := cached + fresh
	could, why := 0, ""
	switch {
	case sh.lost != "":
		could, why = prompt, sh.lost
	case sh.tokens > 0:
		could = min(prompt, sh.tokens)
		switch {
		case slot >= 0 && sh.client != "" && sh.client != client && sh.taken != "":
			why = sh.taken
		case slot >= 0 && sh.client != "" && sh.client != client:
			why = fmt.Sprintf("slot %d was last used by another client (%s)", slot, sh.client)
		case slot < 0 && mc.lastClient != "" && mc.lastClient != client:
			why = fmt.Sprintf("the call named no slot (id_slot) and another client (%s) called this mind since; it may hold the slot", mc.lastClient)
		case sh.client == "":
			why = fmt.Sprintf("the context laid back into the slot (%d tokens) matched only the first %d tokens of the prompt", sh.tokens, cached)
		default:
			why = fmt.Sprintf("the prompt changed at its front: it matched the slot's last context for its first %d tokens only (the engine cannot see the prompt further)", cached)
		}
	}
	cold := could == 0
	reuse := 1.0
	if could > 0 {
		reuse = float64(cached) / float64(could)
	}
	miss := !cold && reuse < s.missFloor() && fresh > s.missFresh()
	mc.add(cached, fresh, cold, miss)
	cf := mc.Clients[client]
	if cf == nil {
		cf = &HealthFigures{}
		mc.Clients[client] = cf
	}
	cf.add(cached, fresh, cold, miss)
	sk := fmt.Sprint(slot)
	if slot < 0 {
		sk = "none"
	}
	sf := mc.Slots[sk]
	if sf == nil {
		sf = &HealthFigures{}
		mc.Slots[sk] = sf
	}
	sf.add(cached, fresh, cold, miss)
	sh.client, sh.tokens, sh.lost, sh.taken = client, prompt+predicted, "", ""
	mc.lastClient = client
	var m CacheMiss
	if miss {
		m = CacheMiss{At: s.cfg.Now(), Mind: mind, Client: client, Slot: slot, Prompt: prompt, Cached: cached, Fresh: fresh,
			Could: could, Reuse: float64(int(reuse*1000)) / 1000, Why: why}
		h.misses = append(h.misses, m)
		if len(h.misses) > keptMisses {
			h.misses = h.misses[len(h.misses)-keptMisses:]
		}
	}
	figs := mc.HealthFigures
	h.mu.Unlock()
	s.say("health", mind, figs)
	if miss {
		s.logf("cache miss: mind %s client %s slot %d: %d of %d prompt tokens cached, %d could have been (reuse %.2f): %s",
			mind, client, slot, cached, prompt, could, m.Reuse, why)
		s.say("cache.miss", mind, m)
	}
}

// HealthOf is GET /engine/v1/health: every mind's figures, or, with only set, the figures of the
// clients only says yes to (a paired client reads its own).
func (s *Supervisor) HealthOf(only func(client string) bool) Health {
	h := &s.health
	h.mu.Lock()
	defer h.mu.Unlock()
	out := Health{Floor: s.missFloor(), Fresh: s.missFresh(), Minds: map[string]*MindHealth{}, Misses: []CacheMiss{}}
	for name, mc := range h.minds {
		mh := &MindHealth{Laid: mc.Laid, Clients: map[string]*HealthFigures{}, Slots: map[string]*HealthFigures{}}
		if only == nil {
			mh.HealthFigures = mc.HealthFigures
			for k, f := range mc.Slots {
				c := *f
				mh.Slots[k] = &c
			}
		}
		for k, f := range mc.Clients {
			if only != nil && !only(k) {
				continue
			}
			c := *f
			mh.Clients[k] = &c
			if only != nil {
				mh.Calls += c.Calls
				mh.Cached += c.Cached
				mh.Fresh += c.Fresh
				mh.Cold += c.Cold
				mh.Misses += c.Misses
				mh.LastPrompt = c.LastPrompt
			}
		}
		if only != nil {
			if len(mh.Clients) == 0 {
				continue
			}
			if t := mh.Cached + mh.Fresh; t > 0 {
				mh.Reuse = float64(mh.Cached) / float64(t)
			}
		}
		out.Minds[name] = mh
	}
	for _, m := range h.misses {
		if only == nil || only(m.Client) {
			out.Misses = append(out.Misses, m)
		}
	}
	return out
}

// Lines is Health in a few lines, for easy-engine health and the log.
func (h Health) Lines() []string {
	names := make([]string, 0, len(h.Minds))
	for n := range h.Minds {
		names = append(names, n)
	}
	sort.Strings(names)
	out := []string{}
	for _, n := range names {
		m := h.Minds[n]
		out = append(out, fmt.Sprintf("%s: %d calls, %d cached, %d fresh, reuse %.0f%%, %d cold, %d misses", n, m.Calls, m.Cached, m.Fresh, m.Reuse*100, m.Cold, m.Misses))
	}
	for _, m := range h.Misses {
		out = append(out, fmt.Sprintf("miss %s %s client %s slot %d: %d/%d cached (could %d): %s", m.At.Format("15:04:05"), m.Mind, m.Client, m.Slot, m.Cached, m.Prompt, m.Could, m.Why))
	}
	return out
}

// otherShapes names the saved contexts of slot under another model, for a why: the files are
// named <model>-slot<slot>.bin (up to f890fbd <model>-<ctx>-<slot>.bin), so a new model leaves them unread.
func otherShapes(m Mind, slots string, slot int) []string {
	ents, err := os.ReadDir(slots)
	if err != nil {
		return nil
	}
	var out []string
	mine := strings.TrimSuffix(filepath.Base(m.Path), ".gguf") + "-"
	for _, e := range ents {
		n := e.Name()
		if (strings.HasSuffix(n, fmt.Sprintf("-slot%d.bin", slot)) || strings.HasSuffix(n, fmt.Sprintf("-%d.bin", slot))) && !strings.HasPrefix(n, mine) {
			out = append(out, n)
		}
	}
	return out
}
