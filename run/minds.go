package run

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/core/gguf"
	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/lifecycle"
	"github.com/CharlesMod/easyEngine/plan"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
)

// Minds are models laid on cards a caller chooses (docs/ENGINE.md section 7m), each its own
// llama-server beside the engine's own mind: one on each card of a two-card machine, or one across
// both. The engine's own mind is untouched by them: it keeps its card, its clients and its yield,
// and counts what minds hold on its card as others. A mind is served at /minds/<name>/... and
// stops when asked, or with the engine.

// MindAsk is POST /engine/v1/minds: a name, and the fit ask it is laid by (its cards needed).
type MindAsk struct {
	Name string `json:"name"`
	FitAsk
	// Spec is the server's speculative decoding (--spec-type): ngram-mod, draft-mtp, ... A
	// draft-mtp on a file with no MTP head (<arch>.nextn_predict_layers) is left out, and said.
	Spec []string `json:"spec,omitempty"`
	// NUMA binds the server's threads and memory to the first card's own NUMA node (numactl),
	// where the machine has more than one node and numactl is installed.
	NUMA bool `json:"numa,omitempty"`
	// Threads is the server's -t; 0 leaves llama-server's own.
	Threads int `json:"threads,omitempty"`
	// Samplers are the mind's sampler profiles by name (official at launch; X-Easy-Sampler picks
	// one per call), for a file no catalogue model matches, or over the catalogue's own.
	Samplers map[string]catalog.SamplerProfile `json:"samplers,omitempty"`
	// DefaultSampler is the profile a call that names none gets (X-Easy-Sampler absent);
	// "" keeps the engine's default for its clients, rp.
	DefaultSampler string `json:"default_sampler,omitempty"`
	// Args are more llama-server flags, laid after the engine's own (such as the draft's cache
	// type, -ctkd q4_0 -ctvd q4_0).
	Args []string `json:"args,omitempty"`
	// SplitMode overrides automatic multi-GPU placement ("auto", "layer", or "tensor").
	// Under "auto" (or empty), dense models default to tensor split on balanced cards while
	// sm_60 MoE models default to layer split.
	SplitMode string `json:"split_mode,omitempty"`
	// MoECacheMiB controls --moe-cache-mib for partial-offload MoE runs (--n-cpu-moe > 0) when
	// not using tensor split: 0 auto-budgets from spare VRAM, > 0 sets an explicit MiB size,
	// and < 0 disables automatic caching.
	MoECacheMiB int `json:"moe_cache_mib,omitempty"`
	// Draft is a drafter model file for draft-dflash2, draft-dflash, draft-dspark, draft-eagle3,
	// draft-mtp, or draft-simple (llama-server --spec-draft-model). When omitted, a catalog
	// model's paired drafter in models/ is used automatically if present.
	Draft string `json:"draft,omitempty"`
	// Projector is a vision projector file (llama-server --mmproj), so the mind reads pictures in
	// its chat (image_url parts). Its card memory is not in the fit; the card must hold it beside.
	Projector string `json:"projector,omitempty"`
	// Lazy, in serve --minds, names a mind without laying it: it is started later by
	// POST /engine/v1/minds {"name"} and stopped by DELETE, its entry kept.
	Lazy bool `json:"lazy,omitempty"`
	// Sleep, in serve --minds, keeps the mind's server off while nobody holds it: it is named, not
	// laid; a call at its door wakes it (the call waits while it is laid, its saved slots laid
	// back), and it sleeps again when its last holder lets go (the last call in the air lands with
	// no attachment open), its slots saved. No clock: the call and the letting go are the events.
	Sleep bool `json:"sleep,omitempty"`
	// Shape is "free" when the engine may re-form the mind by itself from the calls waiting
	// (docs/ENGINE.md section 7o); "" or "fixed" keeps it as asked.
	Shape string `json:"shape,omitempty"`
	// Turns, in serve --minds, lets the mind take turns on its cards (docs/ENGINE.md section 7m):
	// a call to it, asleep or not laid, puts the least recently used other turns-mind on a card it
	// shares to sleep when the cards lack the room, and it is itself put to sleep so for another's
	// turn. Off, the mind is never put to sleep for another, and is laid or refused as ever.
	Turns bool `json:"turns,omitempty"`
	// Backend optionally overrides settings.backends.preference for this mind:
	// "" / "auto" | "llama" | "basalt" | "tempest".
	Backend string `json:"backend,omitempty"`
	// BackendBin optionally specifies the executable path for basalt or tempest.
	BackendBin string `json:"backend_bin,omitempty"`
	// RequireSlotKV forces llama-server native --slot-save-path parking (blocking basalt/tempest).
	RequireSlotKV bool `json:"require_slot_kv,omitempty"`

	// SlotsMax is set when "slots" is "auto" or {"floor", "max"}: once a single (or floor) slot
	// reaches its max ctx, auto-fill turns up parallelism up to SlotsMax while VRAM remains.
	SlotsMax int `json:"-"`

	pre *FitAnswer // a re-forming's fit, asked before the stop: not asked again
}

// Register names a mind without laying it (serve --minds, lazy).
func (s *Supervisor) Register(a MindAsk) {
	a.pre = nil
	a.settle()
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	if s.minds.asks == nil {
		s.minds.asks = map[string]MindAsk{}
	}
	s.minds.asks[a.Name] = a
}

// Mind is one mind, as GET /engine/v1/minds says it.
type Mind struct {
	Name  string         `json:"name"`
	Model string         `json:"model,omitempty"`
	Path  string         `json:"path"`
	Cards []int          `json:"cards"`
	Shape fit.CardsShape `json:"shape"`
	// CtxPerSlot is the ctx per slot the mind has now (a ranged mind's changes; follow it here);
	// CtxMax and CtxFloor are its range, where it was given one.
	CtxPerSlot int       `json:"ctx_per_slot,omitempty"`
	CtxMax     int       `json:"ctx_max,omitempty"`
	CtxFloor   int       `json:"ctx_floor,omitempty"`
	Phase      string    `json:"phase"` // starting | ready | ended
	Why        string    `json:"why,omitempty"`
	Pid        int       `json:"pid,omitempty"`
	Port       int       `json:"port,omitempty"`
	Started    time.Time `json:"started"`
	Log        string    `json:"log"`
	// Sampler is the catalogue model whose sampler profiles the mind takes (its official one at
	// launch; X-Easy-Sampler on a call picks official, rp or structured); "" when none matches.
	Sampler string   `json:"sampler,omitempty"`
	Spec    []string `json:"spec,omitempty"` // the --spec-type it runs with
	// Backend is the active inference runtime ("llama", "basalt", or "tempest"); BackendReason
	// explains why that runtime was selected or why an alternate backend fell back to llama-server.
	Backend       string   `json:"backend,omitempty"`
	BackendReason string   `json:"backend_reason,omitempty"`
	Notes         []string `json:"notes,omitempty"`
	NUMA    int      `json:"numa_node,omitempty"`
	// DefaultSampler is the profile a call naming none gets.
	DefaultSampler string `json:"default_sampler,omitempty"`
	// Load is how long each step of its last laying took, in order (fit, cards, flags, launch,
	// listening, up, laid back, total).
	Load []Took `json:"load,omitempty"`
	// InFlight is the calls in the air through /minds/<name>/; Held the calls waiting at its door
	// while it is re-formed. SlotsNow is each slot's word from its server (GET /engine/v1/minds).
	InFlight int       `json:"in_flight"`
	Held     int       `json:"held,omitempty"`
	SlotsNow []SlotNow `json:"slots_now,omitempty"`

	// LastShape is its last re-forming: from, to, why, and whether the engine chose it.
	LastShape *ShapeNote `json:"last_shape,omitempty"`

	// Learned inference and wake timings from the calibration book (state.json),
	// exposed for ready, asleep, and stopped minds alike so routers can pick the fastest frame.
	PrefillTokPerS  float64 `json:"prefill_tok_s,omitempty"`
	DecodeTokPerS   float64 `json:"decode_tok_s,omitempty"`
	WakeSeconds     float64 `json:"wake_seconds,omitempty"`
	EffectiveBWGbps float64 `json:"effective_bw_gbps,omitempty"`
	BWEfficiencyPct float64 `json:"bw_efficiency_pct,omitempty"`

	profiles  map[string]catalog.SamplerProfile
	projector bool
}

// Took is one step of a laying or a re-forming and how long it took.
type Took struct {
	Step string  `json:"step"`
	S    float64 `json:"s"`
}

// SlotNow is one slot of a ready mind as its server says it: busy while it answers a call.
type SlotNow struct {
	ID   int  `json:"id"`
	Busy bool `json:"busy"`
}

// MindError is a refusal of a mind, with the fit that refused it where there is one.
type MindError struct {
	Status int
	Code   string
	Msg    string
	Fit    *CardFit
}

func (e *MindError) Error() string { return e.Msg }

type mindRun struct {
	Mind
	proc  *lifecycle.Proc
	ready chan struct{} // closed once the phase leaves "starting"
	// drained is closed when the last call in the air leaves, while a re-forming waits on it
	drained chan struct{}
	ask     MindAsk // what it was laid by (its shape: fixed or free)
	// the door's order: calls admitted to the server (at most one a slot), calls waiting their
	// turn, saved slots being read again (each gives way to a call), calls landed since laid
	running int
	queue   []*doorWaiter
	rereads map[int]context.CancelFunc
	landed  int
	// for measuring it again after calls (its card memory grows at call time: pictures, batches)
	seed             fit.Footprint
	gpu              string
	bookKey          string
	peakMiB          int
	readyMiB         int
	recorded         int // the reading last kept in the book
	activeWeightsMiB float64
	activePeakBWGbps float64
	autoing  bool        // a re-forming the engine chose is under way
	held     string      // the rule that last held a narrowing back, said once
	inAir    map[int]int // the guessed prompt tokens of each admitted call
	measured bool        // a measuring is under way
	oom      bool        // it ended with an out-of-memory line
	tried    uint64      // roomSeq+1 of the room a growth last looked at
	holding  int         // attach and detach calls under way (not calls in the air): a sleeping mind stays up for them
	park     *mindPark   // named context KV parking state (mindpark.go)
}

type mindReg struct {
	mu   sync.Mutex
	m    map[string]*mindRun
	asks map[string]MindAsk // every mind named, laid or not: POST {"name"} lays one again
	// shaping holds the door of a mind being re-formed: closed when it is through
	shaping map[string]chan struct{}
	// noRoom is, by name, the last waking of a mind that failed for want of room (too_big): what
	// the call that woke it is told. Cleared by the next waking that starts.
	noRoom  map[string]*MindError
	held    map[string]int // calls waiting at a held door
	waiting map[string]int // calls inside MindEnter, by mind
	lastUse map[string]time.Time
	turn    turnState      // the gate of the minds that take turns (mindturns.go)
	file    string         // serve --minds FILE, where a re-formed shape is kept for the next start
	growth  map[string]int // card memory a mind's calls were seen to add over its reading at ready, by book key
	perfSaveAt map[string]time.Time // last state.json flush per book key for perf stats
	notes   map[string]*ShapeNote
	seq     int
	pic     gpusense.Picture // the cards' ids and buses, read once
	havePic bool
	// ceil / slotCeil: largest ctx / slots an auto-fill mind may be laid at after an OOM; lifted when room frees
	ceil      map[string]int
	slotCeil  map[string]int
	roomSeq   uint64
	growing   bool
	growAgain bool
	noGrow    bool
	given     map[string][2]int // the shape a mind was last given (laid or asked): slots, ctx; a free mind drifts back to it

	// away: the minds gave way to another program (mindyield.go); nothing
	// but their coming back lays them until it is false again
	away bool
	// manualYield: an explicit pre-emptive yield requested via YieldNow (POST /engine/v1/yield).
	manualYield *manualYieldState
	// awayReason / awayMinds / awaySince expose active auto-yield metadata in GET /engine/v1/yield.
	awayReason string
	awayMinds  []string
	awaySince  time.Time
	// forceRelease lets DELETE /engine/v1/yield unstick an active auto-yield immediately.
	forceRelease bool
	// yieldWake wakes mindYieldLoop immediately on manual yield or release.
	yieldWake chan struct{}
	// manualLoop guards the fallback watcher when --yield-to-games is off.
	manualLoop bool
}

func (r *mindReg) byCard() map[int][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	on := map[int][]string{}
	for _, m := range r.m {
		if m.Phase == "ended" {
			continue
		}
		for _, c := range m.Cards {
			on[c] = append(on[c], m.Name)
		}
	}
	for _, v := range on {
		sort.Strings(v)
	}
	return on
}

var mindName = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,31}$`)

// mindKey is the calibration book's key for a model file on a card of one name: the file by its
// path and size (a mind's file is not hashed), the card's name, and the build that runs minds.
func (s *Supervisor) mindKey(path, gpu string) string {
	size := int64(0)
	if st, err := os.Stat(path); err == nil {
		size = st.Size()
	}
	return fit.BookKey(fmt.Sprintf("file:%s:%d", path, size), gpu, "mind:"+filepath.Base(filepath.Dir(s.anyServer())))
}

// calibrateMind reads what a ready mind on one card holds there and keeps it in the book, so a
// later fit of the same file on a card of that name is measured, not predicted.
func (s *Supervisor) calibrateMind(ctx context.Context, m Mind, seed fit.Footprint, gpu string) {
	if len(m.Cards) != 1 {
		return // a split across cards is not calibrated: the book holds one card's reading
	}
	mib, err := s.cfg.Measure(ctx, m.Pid)
	if err != nil || mib <= 0 {
		return
	}
	key := s.mindKey(m.Path, gpu)
	// read at ready, before any call: what calls add (a picture's encoding, larger batches) is
	// kept beside it, as learned for this file on this card, else a projector's guess
	s.minds.mu.Lock()
	if mr := s.minds.m[m.Name]; mr != nil && mr.Pid == m.Pid {
		mr.peakMiB, mr.readyMiB = max(mr.peakMiB, mib), mib
	}
	grow := s.minds.growth[key]
	if m.projector {
		grow = max(grow, projectorCallMiB)
	}
	if mr := s.minds.m[m.Name]; mr != nil && mr.Pid == m.Pid {
		mr.recorded = mib + grow
	}
	s.minds.mu.Unlock()
	s.calibrateAt(m, seed, key, gpu, mib+grow, fmt.Sprintf("%d at ready + %d at call time", mib, grow))
}

// projectorCallMiB is what a mind with a projector was seen to add at call time on a P40 (a
// 26B with its F16 projector: 24026 MiB at ready, 24239 after a picture), until it is measured.
const projectorCallMiB = 256

// mindGPUName returns the GPU label used in book keys for a mind laid on cards.
// Single-card minds keep the exact adapter name (matching calibrateMind's VRAM key);
// multi-card minds join adapter names with "+".
func mindGPUName(adapters []gpusense.Adapter, cards []int) string {
	if len(cards) == 0 {
		return ""
	}
	var names []string
	for _, c := range cards {
		if ad, ok := adapterOf(adapters, c); ok && ad.Name != "" {
			names = append(names, ad.Name)
		}
	}
	return strings.Join(names, "+")
}

// RecordMindPerf records measured prefill and decode speeds (tok/s) from a
// completed inference call into the calibration book (state.json).
func (s *Supervisor) RecordMindPerf(name string, prefillTokS, decodeTokS float64) {
	if name == "" || (prefillTokS <= 0 && decodeTokS <= 0) {
		return
	}
	s.minds.mu.Lock()
	mr := s.minds.m[name]
	var key string
	if mr != nil {
		key = mr.bookKey
		if key == "" && mr.Path != "" {
			gpu := mr.gpu
			if gpu == "" {
				gpu = mindGPUName(s.minds.pic.Adapters, mr.Cards)
			}
			if gpu != "" {
				key = s.mindKey(mr.Path, gpu)
				mr.bookKey = key
			}
		}
	}
	s.minds.mu.Unlock()
	if key == "" {
		return
	}

	now := time.Now()
	s.mu.Lock()
	prev := s.st.Book.PerfOf(key)
	perf, ok := s.st.Book.RecordPerf(key, prefillTokS, decodeTokS, now)
	s.mu.Unlock()
	if !ok {
		return
	}

	var (
		saveNow bool
		saySnap *Mind
	)
	s.minds.mu.Lock()
	if s.minds.perfSaveAt == nil {
		s.minds.perfSaveAt = map[string]time.Time{}
	}
	if perf.Samples <= 3 || now.Sub(s.minds.perfSaveAt[key]) >= 30*time.Second {
		s.minds.perfSaveAt[key] = now
		saveNow = true
	}
	if cur := s.minds.m[name]; cur != nil && cur == mr {
		cur.PrefillTokPerS = perf.PrefillTokPerS
		cur.DecodeTokPerS = perf.DecodeTokPerS
		cur.WakeSeconds = perf.WakeSeconds
		if cur.activeWeightsMiB > 0 && perf.DecodeTokPerS > 0 {
			cur.EffectiveBWGbps = probe.EffectiveBandwidthGBs(cur.activeWeightsMiB, perf.DecodeTokPerS)
			cur.BWEfficiencyPct = probe.BandwidthEfficiencyPct(cur.EffectiveBWGbps, cur.activePeakBWGbps)
		}
		if prev.Samples == 0 ||
			relShift(prev.DecodeTokPerS, perf.DecodeTokPerS) >= 0.15 ||
			relShift(prev.PrefillTokPerS, perf.PrefillTokPerS) >= 0.15 {
			snap := cur.Mind
			saySnap = &snap
		}
	}
	s.minds.mu.Unlock()

	if saveNow {
		s.save()
	}
	if saySnap != nil {
		s.say("minds", name, *saySnap)
	}
}

func relShift(a, b float64) float64 {
	if a <= 0 {
		if b > 0 {
			return 1
		}
		return 0
	}
	d := b - a
	if d < 0 {
		d = -d
	}
	return d / a
}

func (s *Supervisor) recordMindWake(key string, wakeS float64) fit.PerfStats {
	if key == "" || wakeS <= 0 {
		return fit.PerfStats{}
	}
	s.mu.Lock()
	perf, ok := s.st.Book.RecordWake(key, wakeS, time.Now())
	s.mu.Unlock()
	if ok {
		s.save()
	}
	return perf
}

// calibrateAt keeps a reading of a mind's card memory in the book.
func (s *Supervisor) calibrateAt(m Mind, seed fit.Footprint, key, gpu string, mib int, what string) {
	s.mu.Lock()
	c, err := s.st.Book.Calibrate(key, seed, m.Shape.Shape, mib, time.Now())
	s.mu.Unlock()
	if err != nil {
		s.logf("mind %s: measured %d MiB, not recorded: %v", m.Name, mib, err)
		return
	}
	s.logf("mind %s: measured %d MiB on %s (%s), %s", m.Name, mib, gpu, what, c)
	s.save()
}

// mindSlots is where a mind's prompt cache is kept across a stop: one file a slot, named by the
// model's file and the slot, so a mind laid again with the same file lays it back into any shape
// whose slot holds its tokens (slots.json says how many each file has).
func (s *Supervisor) mindSlots(name string) string {
	return filepath.Join(s.dir, "contexts", "minds", name)
}

func slotFile(m Mind, slot int) string {
	return fmt.Sprintf("%s-slot%d.bin", strings.TrimSuffix(filepath.Base(m.Path), ".gguf"), slot)
}

// legacySlotFile is a slot's file as engines up to f890fbd named it (<model>-<ctx>-<slot>.bin):
// the newest of any context, laid back once; its next save is under the new name.
func legacySlotFile(m Mind, slots string, slot int) string {
	got, _ := filepath.Glob(filepath.Join(slots, fmt.Sprintf("%s-*-%d.bin", strings.TrimSuffix(filepath.Base(m.Path), ".gguf"), slot)))
	best, bt := "", time.Time{}
	for _, g := range got {
		if st, err := os.Stat(g); err == nil && st.ModTime().After(bt) {
			best, bt = filepath.Base(g), st.ModTime()
		}
	}
	return best
}

const slotTokensFile = "slots.json"

// slotTokens is how many tokens each saved slot file holds, by file name.
func slotTokens(slots string) map[string]int {
	n := map[string]int{}
	if b, err := os.ReadFile(filepath.Join(slots, slotTokensFile)); err == nil {
		json.Unmarshal(b, &n)
	}
	return n
}

// saveMindSlots saves each slot of a ready mind under its file and notes its tokens; it answers
// the tokens saved, by slot.
func (s *Supervisor) saveMindSlots(m Mind) map[int]int {
	url := fmt.Sprintf("http://127.0.0.1:%d", m.Port)
	dir := s.mindSlots(m.Name)
	toks := slotTokens(dir)
	out := map[int]int{}
	for i := 0; i < m.Shape.Slots; i++ {
		n, err := slotCallMind(url, "save", slotFile(m, i), i)
		if err != nil {
			s.logf("mind %s: %v", m.Name, err)
			continue
		}
		toks[slotFile(m, i)], out[i] = n, n
	}
	if b, err := json.Marshal(toks); err == nil {
		os.WriteFile(filepath.Join(dir, slotTokensFile), b, 0o644)
	}
	if enabled, maxBytes, maxFiles, _ := s.effectiveKVTierBudget(dir); enabled {
		protect := map[string]bool{}
		for i := 0; i < m.Shape.Slots; i++ {
			protect[slotFile(m, i)] = true
		}
		if b, err := os.ReadFile(filepath.Join(dir, parkIndexFile)); err == nil {
			var idx parkIndexDisk
			if json.Unmarshal(b, &idx) == nil {
				for _, e := range idx.Entries {
					protect[e.File] = true
				}
			}
		}
		EnforceSlotCacheDirBudget(dir, maxBytes, maxFiles, protect, s.logf)
	}
	return out
}

// slotCallMind asks a mind's server to save, restore, or erase one slot (llama-server's own
// /slots/<id>?action=); it answers once the server has done it.
func slotCallMind(url, action, file string, slot int) (int, error) {
	payload := "{}"
	if action != "erase" {
		payload = fmt.Sprintf(`{"filename": %q}`, file)
	}
	body := strings.NewReader(payload)
	// Clock: a timeout on one call (the server's own, on this machine); a large cache takes a while.
	c := &http.Client{Timeout: 120 * time.Second}
	r, err := c.Post(fmt.Sprintf("%s/slots/%d?action=%s", url, slot, action), "application/json", body)
	if err != nil {
		return 0, err
	}
	defer r.Body.Close()
	if r.StatusCode != 200 {
		return 0, fmt.Errorf("%s slot %d: %s", action, slot, r.Status)
	}
	var rep struct {
		Restored int `json:"n_restored"`
		Saved    int `json:"n_saved"`
	}
	json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&rep)
	return rep.Restored + rep.Saved, nil
}

// Minds is GET /engine/v1/minds.
func (s *Supervisor) Minds() []Mind {
	type keyRef struct {
		path string
		gpu  string
		key  string
	}
	s.minds.mu.Lock()
	out := []Mind{}
	refs := []keyRef{}
	adapters := append([]gpusense.Adapter(nil), s.minds.pic.Adapters...)
	for _, m := range s.minds.m {
		mm := m.Mind
		mm.CtxPerSlot = mm.Shape.CtxPerSlot
		if m.ask.ranged() {
			mm.CtxMax, mm.CtxFloor = m.ask.Ctx, m.ask.CtxFloor
		}
		mm.Held = s.minds.held[mm.Name]
		out = append(out, mm)
		gpu := m.gpu
		if gpu == "" {
			gpu = mindGPUName(adapters, mm.Cards)
		}
		refs = append(refs, keyRef{path: mm.Path, gpu: gpu, key: m.bookKey})
	}
	for n, a := range s.minds.asks {
		if _, ok := s.minds.m[n]; !ok {
			phase := "stopped"
			if a.Sleep {
				phase = "asleep"
			}
			if s.minds.shaping[n] != nil {
				phase = "laying"
			}
			mm := Mind{Name: n, Model: a.Model, Path: a.Path, Cards: a.Cards, Phase: phase, Held: s.minds.held[n]}
			if a.ranged() {
				mm.CtxMax, mm.CtxFloor = a.Ctx, a.CtxFloor
			} else {
				mm.CtxPerSlot = a.Ctx
			}
			out = append(out, mm)
			refs = append(refs, keyRef{path: mm.Path, gpu: mindGPUName(adapters, mm.Cards)})
		}
	}
	s.minds.mu.Unlock()

	// Overlay persisted book performance/wake stats outside s.minds.mu to avoid lock nesting.
	keys := make([]string, len(refs))
	for i, r := range refs {
		if r.key != "" {
			keys[i] = r.key
		} else if r.path != "" && r.gpu != "" {
			keys[i] = s.mindKey(r.path, r.gpu)
		}
	}
	s.mu.Lock()
	for i, k := range keys {
		if k == "" {
			continue
		}
		if p := s.st.Book.PerfOf(k); p.PrefillTokPerS > 0 || p.DecodeTokPerS > 0 || p.WakeSeconds > 0 {
			out[i].PrefillTokPerS = p.PrefillTokPerS
			out[i].DecodeTokPerS = p.DecodeTokPerS
			out[i].WakeSeconds = p.WakeSeconds
		}
	}
	s.mu.Unlock()
	s.minds.mu.Lock()
	for i := range out {
		if out[i].DecodeTokPerS <= 0 || out[i].EffectiveBWGbps > 0 {
			continue
		}
		if mr := s.minds.m[out[i].Name]; mr != nil && mr.activeWeightsMiB > 0 {
			out[i].EffectiveBWGbps = probe.EffectiveBandwidthGBs(mr.activeWeightsMiB, out[i].DecodeTokPerS)
			out[i].BWEfficiencyPct = probe.BandwidthEfficiencyPct(out[i].EffectiveBWGbps, mr.activePeakBWGbps)
		}
	}
	s.minds.mu.Unlock()

	for i := range out { // each slot busy or not, from the server, outside the lock
		if out[i].Phase == "ready" && (out[i].Backend == "" || out[i].Backend == string(RunnerLlama)) {
			out[i].SlotsNow = slotsNow(fmt.Sprintf("http://127.0.0.1:%d", out[i].Port))
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// MindURL is where the proxy sends /minds/<name>/...; ok is false unless the mind is ready.
func (s *Supervisor) MindURL(name string) (string, bool) {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	m, ok := s.minds.m[name]
	if !ok || m.Phase != "ready" {
		return "", false
	}
	return fmt.Sprintf("http://127.0.0.1:%d", m.Port), true
}

// anyServer is the llama-server of the installed build, else of any build unpacked under backends/.
func (s *Supervisor) anyServer() string {
	s.mu.Lock()
	be, tag := s.st.Backend, s.st.Build
	s.mu.Unlock()
	if be != "" {
		if bin := findServer(backendDir(s.dir, be, tag)); bin != "" {
			return bin
		}
	}
	return findServer(filepath.Join(s.dir, "backends"))
}

// StartMind is POST /engine/v1/minds. It answers once the mind is ready or has ended: the load
// finishing is the event it waits on, never a clock.
func (s *Supervisor) startMind(ctx context.Context, a MindAsk) (Mind, error) {
	if !mindName.MatchString(a.Name) {
		return Mind{}, &MindError{Status: 400, Code: "bad_request", Msg: "a mind's name is 1 to 32 of a-z, 0-9 and -"}
	}
	if a.Model == "" && a.Path == "" { // a mind named before: laid as it was named
		s.minds.mu.Lock()
		known, ok := s.minds.asks[a.Name]
		s.minds.mu.Unlock()
		if !ok {
			return Mind{}, &MindError{Status: 404, Code: "mind_unknown", Msg: "no mind of that name was named: give its model or path"}
		}
		a = known
	}
	a.settle()
	if len(a.Cards) == 0 {
		return Mind{}, &MindError{Status: 400, Code: "bad_request", Msg: "name the cards to lay the mind on (cards)"}
	}
	switch strings.ToLower(strings.TrimSpace(a.SplitMode)) {
	case "", "auto", "layer", "tensor":
	default:
		return Mind{}, &MindError{Status: 400, Code: "bad_request", Msg: "split_mode must be auto, layer, or tensor"}
	}
	switch strings.ToLower(strings.TrimSpace(a.Backend)) {
	case "", "auto", "llama", "basalt", "tempest":
	default:
		return Mind{}, &MindError{Status: 400, Code: "bad_request", Msg: "backend must be auto, llama, basalt, or tempest"}
	}
	defer s.turnPoke() // a laying or its failing is an event the waiting turns look again on
	t0, last := time.Now(), time.Now()
	var load []Took
	var loadMu sync.Mutex
	mark := func(step string) { // how long each step of the laying took
		loadMu.Lock()
		now := time.Now()
		load = append(load, Took{step, now.Sub(last).Seconds()})
		last = now
		loadMu.Unlock()
	}
	s.Register(a)
	s.minds.mu.Lock()
	if s.minds.shaping == nil {
		s.minds.shaping = map[string]chan struct{}{}
	}
	if s.minds.shaping[a.Name] == nil { // a call to the mind waits at its door while it is laid (a re-forming holds it already)
		door := make(chan struct{})
		s.minds.shaping[a.Name] = door
		defer func() {
			s.minds.mu.Lock()
			if s.minds.shaping[a.Name] == door {
				delete(s.minds.shaping, a.Name)
			}
			s.minds.mu.Unlock()
			close(door)
		}()
	}
	if s.minds.m == nil {
		s.minds.m = map[string]*mindRun{}
	}
	if m, ok := s.minds.m[a.Name]; ok && m.Phase != "ended" {
		s.minds.mu.Unlock()
		return Mind{}, &MindError{Status: 409, Code: "conflict", Msg: "a mind of that name runs: stop it first"}
	}
	s.minds.mu.Unlock()
	var ans FitAnswer
	var err error
	if a.pre != nil {
		ans = *a.pre
	} else if a.Turns {
		var done func()
		ta := a // an auto-fill mind takes its turn for its floor; the shape is picked once it has the room
		if a.ranged() {
			ta.Ctx, ta.CtxFloor = a.CtxFloor, 0
		}
		ans, done, err = s.takeTurn(ctx, ta)
		defer done()
		if err == nil && a.autoFill() && fitOf(ans) != nil && fitOf(ans).Fits == "yes" {
			_, _, ans, err = s.pickShape(ctx, a, 0)
		}
	} else if a.autoFill() {
		_, _, ans, err = s.pickShape(ctx, a, 0)
	} else {
		ans, err = s.Fit(ctx, a.FitAsk)
	}
	if err != nil {
		if errors.Is(err, ErrNoFitModel) {
			return Mind{}, &MindError{Status: 404, Code: "model_unknown", Msg: err.Error()}
		}
		return Mind{}, err
	}
	mark("fit")
	cf := ans.Across
	if len(ans.Alone) > 0 {
		cf = &ans.Alone[0]
	}
	if cf == nil || cf.Fits != "yes" {
		return Mind{}, &MindError{Status: 409, Code: "too_big", Msg: "it does not fit those cards: " + cf.Why, Fit: cf}
	}
	if ans.Path == "" {
		return Mind{}, &MindError{Status: 409, Code: "not_installed", Msg: "the model is not on this machine: install it, or name its file (path)"}
	}
	// the cards' ids and buses do not change while the engine runs: the picture of the last
	// laying serves (a nvidia-smi and /proc reading costs seconds on a busy machine)
	s.minds.mu.Lock()
	pic, havePic := s.minds.pic, s.minds.havePic
	s.minds.mu.Unlock()
	if !havePic {
		if pic, _, _, err = s.cardsNow(ctx); err != nil {
			return Mind{}, err
		}
		s.minds.mu.Lock()
		s.minds.pic, s.minds.havePic = pic, true
		s.minds.mu.Unlock()
	}
	var uuids []string
	var amdIndices []int
	metal := false // the mind is laid on Apple silicon's one GPU: no CUDA device list
	for _, c := range a.Cards {
		ad, ok := adapterOf(pic.Adapters, c)
		if ok && ad.Unified && ad.UUID == "" {
			metal = true // Apple silicon: one GPU, and Metal takes it without being told
			continue
		}
		if ok && strings.EqualFold(ad.Vendor, "amd") && ad.UUID == "" {
			amdIndices = append(amdIndices, ad.Index)
			continue
		}
		if !ok || ad.UUID == "" {
			return Mind{}, &MindError{Status: 409, Code: "card_unknown", Msg: fmt.Sprintf("card %d has no id to hold a server to", c)}
		}
		uuids = append(uuids, ad.UUID)
	}
	mark("cards")
	port, err := freePort()
	if err != nil {
		return Mind{}, err
	}
	shape := *cf.Shape
	// the catalogue model the file is, by its name: its official sampler at launch, its profiles per call
	var notes []string
	var samplerID string
	var profiles map[string]catalog.SamplerProfile
	var official *catalog.SamplerProfile
	var catModel *catalog.Model
	if cat, err := s.catalog(); err == nil {
		if a.Model != "" {
			if cm, ok := cat.Model(a.Model); ok {
				c := cm
				catModel = &c
			}
		}
		if cm, ok := cat.ModelByName(filepath.Base(ans.Path)); ok {
			if catModel == nil {
				c := cm
				catModel = &c
			}
			if len(cm.Sampler) > 0 {
				samplerID, profiles = cm.ID, cm.Sampler
				if p, ok := cm.Sampler[catalog.ProfileOfficial]; ok {
					official = &p
				}
			}
		}
	}
	if len(a.Samplers) > 0 { // the mind's own profiles, over the catalogue's
		merged := map[string]catalog.SamplerProfile{}
		for k, v := range profiles {
			merged[k] = v
		}
		for k, v := range a.Samplers {
			merged[k] = v
		}
		profiles = merged
		if samplerID == "" {
			samplerID = "own"
		}
		if p, ok := profiles[catalog.ProfileOfficial]; ok {
			official = &p
		}
	}
	if samplerID == "" {
		notes = append(notes, "no catalogue model matches the file's name: no sampler at launch, X-Easy-Sampler passes through")
	}
	hw, herr := s.Hardware(ctx, false)
	var primaryGPU probe.GPU
	var activeGPUs []probe.GPU
	var hasPrimaryGPU bool
	if !metal {
		for idxPos, cid := range a.Cards {
			if ad, ok := adapterOf(pic.Adapters, cid); ok {
				g := probe.GPU{Index: ad.Index, Vendor: ad.Vendor, Name: ad.Name, VRAMTotalMiB: ad.DedicatedMiB, PeakBWGbps: probe.PeakBandwidthGBs(ad.Name)}
				if herr == nil {
					for _, hg := range hw.GPUs {
						if hg.Index == ad.Index {
							g = hg
							break
						}
					}
				}
				activeGPUs = append(activeGPUs, g)
				if idxPos == 0 {
					primaryGPU = g
					hasPrimaryGPU = true
				}
			}
		}
	}

	choice := SelectBackend(BackendGateInput{
		Preference:    a.Backend,
		BinOverride:   a.BackendBin,
		BackendsCfg:   s.BackendsSettings(),
		DataDir:       s.dir,
		GPUs:          activeGPUs,
		ModelPath:     ans.Path,
		Args:          a.Args,
		Spec:          a.Spec,
		Projector:     a.Projector,
		RequireSlotKV: a.RequireSlotKV,
	})
	s.logf("mind %s: backend=%s (%s)", a.Name, choice.Kind, choice.Reason)
	if choice.Kind != RunnerLlama {
		return s.startAltMind(ctx, a, ans, shape, choice, port, pic, uuids, amdIndices, activeGPUs, samplerID, profiles, notes, t0, load, mark)
	}
	if IsBasaltPack(ans.Path) || (a.Backend != "" && !strings.EqualFold(a.Backend, "auto") && !strings.EqualFold(a.Backend, "llama")) {
		notes = append(notes, choice.Reason)
	}
	bin := s.anyServer()
	if bin == "" {
		return Mind{}, &MindError{Status: 409, Code: "no_backend", Msg: "no llama.cpp build is installed"}
	}
	help := helpOf(bin, s.cfg.ExtraEnv)
	var known map[string]bool
	if help != nil {
		known = help.Flags
	}
	mark("flags")
	headroomMiB := max(0, cf.FreeMiB-shape.VRAMMiB)
	args, _ := BuildArgs(ans.Path, shape.Shape, "127.0.0.1", port, a.Name, known, official)
	// Look up any empirically tuned winner for this exact (topology, backend, model) tuple.
	var tuned TuneEntry
	var tunedKey TuneKey
	var hasTuned bool
	if len(activeGPUs) > 0 {
		topo := probe.AnalyzeTopology(activeGPUs)
		tunedKey = TuneKey{
			TopoFingerprint: topo.Fingerprint,
			BackendTag:      s.backendNow(),
			ModelKey:        filepath.Base(ans.Path),
		}
		if e, ok := LoadTuneStore(s.dir).Lookup(tunedKey); ok {
			tuned, hasTuned = e, true
		}
	}
	if hasPrimaryGPU && plan.AccelOf(s.backendNow()) == "cuda" {
		ub := RecommendedUBatchFor(primaryGPU, shape.CtxPerSlot, headroomMiB)
		if hasTuned && tuned.UBatch > 0 {
			ub = tuned.UBatch
		}
		args = withUBatch(args, ub, known)
	} else if hasTuned && tuned.UBatch > 0 {
		args = withUBatch(args, tuned.UBatch, known)
	}
	if hasTuned && tuned.LayeredPrefill != nil && known != nil {
		if *tuned.LayeredPrefill && known["--layered-prefill"] {
			args = mergeMindArgs(args, []string{"--layered-prefill"}, help)
		} else if !*tuned.LayeredPrefill && known["--no-layered-prefill"] {
			args = mergeMindArgs(args, []string{"--no-layered-prefill"}, help)
		}
	}
	splitChoice := a.SplitMode
	if splitChoice == "" && hasTuned && tuned.SplitMode != "" {
		splitChoice = tuned.SplitMode
	}
	args = append(args, mindCardArgsForGPUs(shape, help, splitChoice, activeGPUs, ans.moe)...)
	specAsk := a
	tunedDraftNMax := 0
	if len(specAsk.Spec) == 0 && hasTuned && tuned.SpecType != "" {
		specAsk.Spec = []string{tuned.SpecType}
		if specAsk.Draft == "" && tuned.SpecDraftModel != "" {
			specAsk.Draft = tuned.SpecDraftModel
		}
		tunedDraftNMax = tuned.SpecDraftNMax
	}
	spec, resolvedDraft, defaultNMax, specNotes := s.resolveMindSpec(specAsk, ans.Path, help, catModel)
	notes = append(notes, specNotes...)
	if len(spec) > 0 {
		args = append(args, "--spec-type", strings.Join(spec, ","))
	}
	if a.Projector != "" {
		if _, err := os.Stat(a.Projector); err != nil {
			return Mind{}, &MindError{Status: 409, Code: "projector_unknown", Msg: "the projector file is not there: " + err.Error()}
		}
		args = append(args, "--mmproj", a.Projector)
	}
	if resolvedDraft != "" {
		args = append(args, "--spec-draft-model", resolvedDraft)
	}
	wantNMax := tunedDraftNMax
	if wantNMax <= 0 {
		wantNMax = defaultNMax
	}
	if wantNMax > 0 && len(spec) > 0 && (help == nil || help.Has("--spec-draft-n-max")) {
		args = append(args, "--spec-draft-n-max", fmt.Sprint(wantNMax))
	}
	if known["--fit"] { // the engine has fitted the shape itself: llama-server's own fitting is skipped
		args = append(args, "--fit", "off")
	}
	if herr == nil {
		if al := AntiLagArgs(known, hw, shape.Shape); len(al) > 0 {
			args = mergeMindArgs(args, al, help)
		}
	}
	if a.Threads > 0 {
		args = mergeMindArgs(args, []string{"-t", fmt.Sprint(a.Threads)}, help)
	} else if hasTuned && tuned.Threads > 0 && (known == nil || has(known, "-t", "--threads")) {
		args = mergeMindArgs(args, []string{"-t", fmt.Sprint(tuned.Threads)}, help)
	}
	args = mergeMindArgs(args, a.Args, help)
	// Add --moe-cache-mib for partial-offload MoE runs unless already explicitly set in Args.
	hasExplicitMoECache := false
	hasExplicitMoEShare := false
	for _, g := range group(a.Args) {
		if sameFlagName(g[0], "--moe-cache-cpu-share", help) {
			hasExplicitMoEShare = true
		}
	}
	for _, g := range group(args) {
		if sameFlagName(g[0], "--moe-cache-mib", help) {
			hasExplicitMoECache = true
			break
		}
	}
	effSplit := effectiveSplitMode(args, help)
	effNCpuMoe := effectiveNCpuMoe(args, help)
	if !hasExplicitMoECache {
		wantMC := a.MoECacheMiB
		if wantMC == 0 && hasTuned && tuned.MoECacheMiB != 0 {
			wantMC = tuned.MoECacheMiB
		}
		if mc := moeCacheArgs(wantMC, effNCpuMoe, effSplit, headroomMiB, known); len(mc) > 0 {
			args = append(args, mc...)
		}
	}
	// Apply tuned or probed PCIe/RAM link-budget --moe-cache-cpu-share when partial MoE caching is active.
	if !hasExplicitMoEShare && effSplit != "tensor" && effNCpuMoe > 0 && known != nil && known["--moe-cache-cpu-share"] {
		if cacheMiB := activeIntFlag(args, "--moe-cache-mib", "--moe-cache-mib"); cacheMiB > 0 {
			switch {
			case hasTuned && tuned.MoECacheCPUShare != nil:
				shape.MoeCacheCPUShare = *tuned.MoECacheCPUShare
				args = withMoECacheCPUShare(args, *tuned.MoECacheCPUShare, help)
			case hasPrimaryGPU && herr == nil:
				if share, ok := plan.RecommendedMoECacheCPUShare(hw, primaryGPU, cacheMiB, effNCpuMoe, ans.expertMiBPerLayer); ok {
					shape.MoeCacheCPUShare = share
					args = withMoECacheCPUShare(args, share, help)
				}
			}
		}
	}
	var activePeakBW float64
	if effSplit == "tensor" && len(activeGPUs) > 1 {
		for _, g := range activeGPUs {
			bw := g.PeakBWGbps
			if bw <= 0 {
				bw = probe.PeakBandwidthGBs(g.Name)
			}
			activePeakBW += bw
		}
	} else if hasPrimaryGPU {
		activePeakBW = primaryGPU.PeakBWGbps
		if activePeakBW <= 0 {
			activePeakBW = probe.PeakBandwidthGBs(primaryGPU.Name)
		}
	}
	launchBin, numaNode := bin, -1
	if a.NUMA {
		if ad, ok := adapterOf(pic.Adapters, a.Cards[0]); ok {
			if n, ok := numaNodeOf(ad.PCI); ok {
				if nb, err := exec.LookPath("numactl"); err == nil {
					numaNode = n
					args = append([]string{fmt.Sprintf("--cpunodebind=%d", n), fmt.Sprintf("--membind=%d", n), bin}, args...)
					launchBin = nb
				} else {
					notes = append(notes, "numa asked, but numactl is not installed")
				}
			}
		}
	}
	slots := s.mindSlots(a.Name)
	os.MkdirAll(slots, 0o755)
	args = append(args, "--slot-save-path", slots+string(os.PathSeparator))
	env := append([]string{}, s.cfg.ExtraEnv...)
	if !metal {
		env = append(env, "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES="+strings.Join(uuids, ","))
		if len(activeGPUs) > 0 {
			if acc := GPUAccelForGPUs(activeGPUs, plan.AccelOf(s.backendNow()), env); len(acc.Env) > 0 {
				env = append(env, acc.Env...)
				s.logf("mind %s: accel: %s", a.Name, acc.Note)
			}
		}
	}
	if hasTuned && len(tuned.Env) > 0 {
		for _, kv := range tuned.Env {
			k, v, ok := strings.Cut(kv, "=")
			if ok && !hasEnvKey(s.cfg.ExtraEnv, k) {
				env = withEnvOverride(env, k, v)
			}
		}
	}
	logPath := filepath.Join(s.dir, "logs", "mind-"+a.Name+".log")
	os.MkdirAll(filepath.Dir(logPath), 0o755)
	sink, err := lifecycle.OpenLog(logPath)
	if err != nil {
		return Mind{}, err
	}
	s.minds.mu.Lock()
	note := s.minds.notes[a.Name]
	s.minds.mu.Unlock()
	if s.minds.given == nil {
		s.minds.given = map[string][2]int{}
	}
	if _, ok := s.minds.given[a.Name]; !ok {
		s.minds.given[a.Name] = [2]int{a.Slots, shape.CtxPerSlot}
	}
	mr := &mindRun{ask: a, inAir: map[int]int{}, activeWeightsMiB: ans.activeWeightsMiB, activePeakBWGbps: activePeakBW, Mind: Mind{Name: a.Name, Model: ans.Model, Path: ans.Path, Cards: append([]int(nil), a.Cards...), Shape: shape, CtxPerSlot: shape.CtxPerSlot,
		Phase: "starting", Port: port, Started: time.Now(), Log: logPath,
		Sampler: samplerID, Spec: spec, Backend: string(choice.Kind), BackendReason: choice.Reason, Notes: notes, NUMA: max(numaNode, 0), DefaultSampler: a.DefaultSampler, profiles: profiles, projector: a.Projector != "", LastShape: note}, ready: make(chan struct{})}
	url := fmt.Sprintf("http://127.0.0.1:%d", port)
	var once sync.Once
	settle := func(phase, why string) {
		once.Do(func() {
			s.minds.mu.Lock()
			mr.Phase, mr.Why = phase, why
			m := mr.Mind
			s.minds.mu.Unlock()
			s.say("minds", m.Name, m)
			close(mr.ready)
		})
	}
	listening := false
	asking := make(chan struct{}, 1)
	// watchdog for silence: a mind's server that says nothing for LoadTimeout while loading has hung
	quiet := host.NewSilence(s.cfg.LoadTimeout, func() { settle("ended", "the server said nothing while loading") })
	sink.OnLine(func(l string) {
		quiet.Heard()
		if !listening && saysListening(l) {
			listening = true
			mark("listening")
		}
		if !listening {
			return
		}
		select { // up (or ended): no more asking
		case <-mr.ready:
			return
		default:
		}
		select { // one /health a line at most, and only while none is asked
		case asking <- struct{}{}:
			go func() {
				defer func() { <-asking }()
				// Clock: a timeout on one call (the server's own /health, on this machine).
				c := &http.Client{Timeout: 5 * time.Second}
				if r, err := c.Get(url + "/health"); err == nil {
					r.Body.Close()
					if r.StatusCode == 200 {
						quiet.Stop()
						mark("up")
						// the cache it kept at its last stop is laid back before the mind is
						// served, so a first call finds its prefix there
						s.minds.mu.Lock()
						m := mr.Mind
						s.minds.mu.Unlock()
						refill, held := s.layBackMind(m, url, slots)
						s.recoverParkOnLayBack(mr, held)
						mark("laid back")
						loadMu.Lock()
						took := append(append([]Took(nil), load...), Took{"total", time.Since(t0).Seconds()})
						loadMu.Unlock()
						s.minds.mu.Lock()
						mr.Load = took
						s.minds.mu.Unlock()
						settle("ready", "")
						go s.rereadSlots(mr, url, refill)
					}
				}
			}()
		default:
		}
	})
	if metal {
		s.logf("mind %s: %s %s", a.Name, launchBin, strings.Join(args, " "))
	} else {
		s.logf("mind %s: CUDA_VISIBLE_DEVICES=%s %s %s", a.Name, strings.Join(uuids, ","), launchBin, strings.Join(args, " "))
	}
	proc, err := s.cfg.Group.Launch(lifecycle.Spec{Name: "llama-server", Path: launchBin, Args: args, Dir: filepath.Dir(bin), Env: llamaEnv(bin, env), Log: sink})
	mark("launch")
	if err != nil {
		quiet.Stop()
		sink.Close()
		return Mind{}, err
	}
	s.minds.mu.Lock()
	mr.proc, mr.Pid = proc, proc.Pid
	s.minds.m[a.Name] = mr
	snap := mr.Mind
	s.minds.mu.Unlock()
	s.say("minds", a.Name, snap)
	go func() {
		<-proc.Done()
		quiet.Stop()
		sink.Close()
		oom, _ := ParseOOM(proc.Tail())
		s.minds.mu.Lock()
		wasReady := mr.Phase == "ready"
		mr.oom = oom
		s.minds.mu.Unlock()
		if hasTuned && !wasReady {
			_ = LoadTuneStore(s.dir).MarkLoadFailed(tunedKey)
			s.logf("mind %s: tuned profile %q failed during startup; latched load_failed in tune.json", mr.Name, tuned.Winner)
		}
		settle("ended", "the server ended while loading: "+lastLine(proc.Tail()))
		s.minds.mu.Lock()
		still := s.minds.m[mr.Name] == mr
		if mr.Phase != "ended" {
			mr.Phase, mr.Why = "ended", "the server ended"
		}
		m := mr.Mind
		s.minds.mu.Unlock()
		if still { // a mind stopped by StopMind is already said gone
			s.say("minds", m.Name, m)
		}
		if still && wasReady && oom && a.autoSlots() && m.Shape.Slots > max(1, a.Slots) {
			s.capSlots(m.Name, m.Shape.Slots-1)
			s.logf("mind %s: ran out of memory at %d x %d after it was up; laying it at %d slots", m.Name, m.Shape.Slots, m.Shape.CtxPerSlot, m.Shape.Slots-1)
			go s.StartMind(context.Background(), MindAsk{Name: m.Name})
		} else if still && wasReady && oom && a.ranged() && m.Shape.CtxPerSlot-ctxStep >= a.CtxFloor {
			// out of memory on a request, after it was up: laid once more a step under, in the
			// ceiling its failure sets (each such failure lowers it, so this ends at the floor)
			s.capCtx(m.Name, m.Shape.CtxPerSlot-ctxStep)
			s.logf("mind %s: ran out of memory at %d per slot after it was up; laying it a step down", m.Name, m.Shape.CtxPerSlot)
			go s.StartMind(context.Background(), MindAsk{Name: m.Name})
		}
	}()
	select {
	case <-mr.ready:
	case <-ctx.Done(): // the caller left; the mind goes on loading
	}
	s.minds.mu.Lock()
	m := mr.Mind
	s.minds.mu.Unlock()
	if m.Phase == "ready" {
		gpu := mindGPUName(pic.Adapters, m.Cards)
		key := ""
		if gpu != "" && m.Path != "" {
			key = s.mindKey(m.Path, gpu)
		}
		wakeS := time.Since(t0).Seconds()
		for _, tk := range m.Load {
			if tk.Step == "total" && tk.S > 0 {
				wakeS = tk.S
			}
		}
		perf := s.recordMindWake(key, wakeS)
		s.minds.mu.Lock()
		mr.gpu, mr.bookKey = gpu, key
		mr.PrefillTokPerS = perf.PrefillTokPerS
		mr.DecodeTokPerS = perf.DecodeTokPerS
		mr.WakeSeconds = perf.WakeSeconds
		s.minds.mu.Unlock()

		singleGPU := ""
		if ad, ok := adapterOf(pic.Adapters, m.Cards[0]); ok {
			singleGPU = ad.Name
		}
		if seed, _, _, err := s.footprintFor(a.Model, a.Path, ans.KVType); err == nil {
			seed = s.mtpSeed(seed, ans.Path, a.FitAsk)
			seed = s.draftSeed(seed, ans.Path, a.FitAsk)
			s.minds.mu.Lock()
			mr.seed = seed
			s.minds.mu.Unlock()
			go s.calibrateMind(context.Background(), m, seed, singleGPU)
		}
	}
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	return mr.Mind, nil
}

// StopMind is DELETE /engine/v1/minds/<name>: the server is stopped and the mind said gone.
func (s *Supervisor) StopMind(name string) error {
	return s.stopMind(name, false)
}

func (s *Supervisor) stopMind(name string, skipSave bool) error {
	s.minds.mu.Lock()
	m, ok := s.minds.m[name]
	if ok {
		delete(s.minds.m, name)
	}
	s.minds.mu.Unlock()
	if !ok {
		return &MindError{Status: 404, Code: "mind_unknown", Msg: "no mind of that name"}
	}
	if m.proc != nil && !m.proc.Exited() {
		if m.Phase == "ready" && !skipSave && (m.Backend == "" || m.Backend == string(RunnerLlama)) { // its prompt cache kept for the next time it is laid
			if kvt := s.KVTierSettings(); !strings.EqualFold(kvt.Mode, "off") && kvt.ParkOnPressure && m.park != nil {
				m.park.parkIdleSlots(false, s.logf, name)
			}
			s.saveParkOnStop(m)
			s.saveMindSlots(m.Mind)
		}
		m.proc.Stop(10 * time.Second) // the lifecycle's own grace before a kill
	}
	s.turnPoke()
	s.endSeats(name)
	s.sayGone("minds", name)
	s.sayGone("health", name)
	s.roomEvent(true) // its memory is free: a ranged mind looks to grow
	return nil
}

// stopMinds stops every mind, keeping each one's cache, as the engine ends.
func (s *Supervisor) stopMinds() {
	s.minds.mu.Lock()
	s.minds.noGrow = true
	s.minds.mu.Unlock()
	for _, m := range s.Minds() {
		s.StopMind(m.Name)
	}
}

// MindSampler is a ready mind's sampler profiles, for X-Easy-Sampler on its route.
func (s *Supervisor) MindSampler(name string) (profiles map[string]catalog.SamplerProfile, policy, dflt string) {
	policy = s.Sampler().Policy
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	m, ok := s.minds.m[name]
	if !ok {
		return nil, policy, ""
	}
	return m.profiles, policy, m.DefaultSampler
}

// hasMTP reports whether a GGUF file carries a multi-token prediction head: its
// <arch>.nextn_predict_layers above 0 (how llama.cpp is told a head is there, for draft-mtp).
func hasMTP(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return false
	}
	g, err := gguf.ReadHeader(f, st.Size(), false)
	if err != nil {
		return false
	}
	n, _ := g.Meta[g.Meta["general.architecture"].Str+".nextn_predict_layers"].Int()
	return n > 0
}

// numaNodeOf is the NUMA node a PCI device sits on (Linux: /sys/bus/pci/devices/<bus id>/numa_node);
// false where the machine has one node or does not say.
func numaNodeOf(pci string) (int, bool) {
	if pci == "" {
		return 0, false
	}
	b, err := os.ReadFile(filepath.Join("/sys/bus/pci/devices", strings.ToLower(pci), "numa_node"))
	if err != nil {
		return 0, false
	}
	var n int
	if _, err := fmt.Sscan(strings.TrimSpace(string(b)), &n); err != nil || n < 0 {
		return 0, false
	}
	return n, true
}

// layBackMind restores each slot of m from the file its last stop saved (a file of another model
// or shape is not there, by its name), and starts the mind's cache health count with what each
// slot holds now, or why a saved context is not there.
func (s *Supervisor) layBackMind(m Mind, url, slots string) (refill map[int][]int32, held map[int]int) {
	held, lost := map[int]int{}, map[int]string{}
	refill = map[int][]int32{}
	toks := slotTokens(slots)
	for i := 0; i < m.Shape.Slots; i++ {
		f := slotFile(m, i)
		if _, err := os.Stat(filepath.Join(slots, f)); err != nil {
			f = legacySlotFile(m, slots, i)
		}
		if f == "" {
			if others := otherShapes(m, slots, i); len(others) > 0 {
				lost[i] = fmt.Sprintf("the saved context of slot %d is of another model (%s), not laid back into this one", i, strings.Join(others, ", "))
			}
			continue
		}
		if n, ok := toks[f]; ok && n > m.Shape.CtxPerSlot {
			lost[i] = fmt.Sprintf("the saved context of slot %d (%d tokens) does not fit a slot of %d tokens", i, n, m.Shape.CtxPerSlot)
			continue
		}
		n, err := slotCallMind(url, "restore", f, i)
		if err != nil && m.Shape.Slots > 0 {
			// a slot file holds the cache in the server's own streams, one a slot: into another
			// count of slots it is refused (n_stream mismatch). Its tokens are read again instead.
			if t := slotFileTokens(filepath.Join(slots, f)); len(t) > 0 && len(t) <= m.Shape.CtxPerSlot {
				s.logf("mind %s: slot %d not laid back from %s (%v): its %d tokens are read again", m.Name, i, f, err, len(t))
				refill[i], held[i] = t, len(t)
				continue
			}
		}
		if err != nil {
			s.logf("mind %s: %v", m.Name, err)
			lost[i] = fmt.Sprintf("the saved context %s was not laid back: %v", f, err)
		} else {
			s.logf("mind %s: slot %d laid back from %s (%d tokens)", m.Name, i, f, n)
			if n > 0 {
				held[i] = n
			}
		}
	}
	s.healthLaid(m.Name, held, lost)
	return refill, held
}

// slotFileTokens reads the tokens at the head of a llama-server slot file (magic "ggsq", version,
// a count, then the server's token list: [-1, chunks, n, n tokens, ...] in this build, else n tokens).
func slotFileTokens(path string) []int32 {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	var head [3]uint32
	if binary.Read(f, binary.LittleEndian, &head) != nil || head[0] != 0x67677371 || head[2] > 1<<24 {
		return nil
	}
	t := make([]int32, head[2])
	if binary.Read(f, binary.LittleEndian, t) != nil {
		return nil
	}
	if len(t) >= 3 && t[0] == -1 && int(t[2]) <= len(t)-3 {
		t = t[3 : 3+t[2]]
	}
	for _, x := range t {
		if x < 0 { // a picture's place, or a layout this does not know: not read again
			return nil
		}
	}
	return t
}

// MindFace is one mind as a client of the old single-model engine would read it: its model, its
// phase in that engine's words, and its shape. A mind that is asleep or stopped but wakes on a
// call (Sleep or Turns) reads "ready", the call being what loads it. ok is false for no such mind.
func (s *Supervisor) MindFace(name string) (model, phase string, shape fit.Shape, ok bool) {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	ask, asked := s.minds.asks[name]
	wakes := asked && (ask.Sleep || ask.Turns)
	model = ask.Model
	if ask.Model == "" && ask.Path != "" {
		model = strings.TrimSuffix(filepath.Base(ask.Path), filepath.Ext(ask.Path))
	}
	if m, laid := s.minds.m[name]; laid {
		if m.Model != "" {
			model = m.Model
		} else if m.Path != "" {
			model = strings.TrimSuffix(filepath.Base(m.Path), filepath.Ext(m.Path))
		}
		switch m.Phase {
		case "ready":
			phase = "ready"
		case "starting":
			phase = "loading"
		default: // ended
			phase = "sleeping"
			if wakes {
				phase = "ready"
			}
		}
		return model, phase, m.Shape.Shape, true
	}
	if !asked {
		return "", "", fit.Shape{}, false
	}
	switch {
	case s.minds.shaping[name] != nil:
		phase = "loading"
	case wakes:
		phase = "ready"
	default:
		phase = "sleeping"
	}
	return model, phase, fit.Shape{}, true
}

// MindNoRoom is the last waking of the named mind that failed because it does not fit its cards
// (nil when it did not fail so, or has been woken since).
func (s *Supervisor) MindNoRoom(name string) *MindError {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	return s.minds.noRoom[name]
}
