package run

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/lifecycle"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/yield"
)

// The minds give way to another program's use of their card, the same way the engine's own model
// server gives way beside a game (yield.go), on Linux, Windows and macOS alike. The minds are the
// ones laid by `serve --minds` and POST /engine/v1/minds, with --yield-to-games on.
//
// What is read, once a second (the yield's own period, Every: no platform tells of memory taken on
// a card as an event, so this is the level the engine's own yield reads too):
//   - Linux and Windows: each program's memory on the minds' cards, by process (NVML or nvidia-smi
//     on NVIDIA, the DRM fdinfo on AMD and Intel, the GPU Process Memory counters on Windows), less
//     the engine's own and every process under it, set against what each held when the minds were
//     last all ready;
//   - macOS (Apple silicon: the GPU's memory is the machine's own and no process is told apart):
//     the whole GPU's "In use system memory" (IOAccelerator), and the memory itself: macOS's
//     pressure level at critical, or its free level unifiedMemDropPct points or more under what it
//     was ("warn" alone is not asked for: a 16 GB Mac with its person's apps and a 4B laid goes to
//     warn and back by itself).
// A program holding more than the Floor (128 MiB unless --yield-floor-mib says finer) over what it
// held, or a newcomer holding more than the Floor, on two readings in a row, makes the minds give
// way: each running mind is stopped with its slots saved (StopMind), so its prompt cache is laid
// back when it comes again.
// It comes again, after Steady, in one of two ways, as the engine's own does beside a program that
// is not a game: the other program's use is gone (every program within half the Floor of what it
// held before), or it has held steady (no program moved by more than half the Floor) and the minds
// are laid beside it, where their shape still fits (StartMind fits before it lays). A mind that
// does not fit beside it waits for the readings to move before it is tried again.

// unifiedMemDropPct: points of the free level (of the RAM) the person's work must take, about
// 1.6 GB on a 16 GB Mac, before the minds give way to it.
const unifiedMemDropPct = 10

// darwinRow is the one row a Mac reads: every program's GPU memory, the minds' own included.
const darwinRow = -1

type mindYieldReading struct {
	pressure int            // macOS: 1 normal, 2 warn, 4 critical (0 unread)
	freePct  int            // macOS: the free level
	others   map[int]int    // pid -> MiB on the minds' cards, of programs not the engine's (macOS: darwinRow)
	names    map[int]string // pid -> program name
	ok       bool
}

func (r mindYieldReading) total() int {
	t := 0
	for _, v := range r.others {
		t += v
	}
	return t
}

func (r mindYieldReading) name(pid int) string {
	if pid == darwinRow {
		return "other programs"
	}
	if n := r.names[pid]; n != "" {
		return fmt.Sprintf("%s (pid %d)", n, pid)
	}
	return fmt.Sprintf("pid %d", pid)
}

func (r mindYieldReading) String() string {
	var b strings.Builder
	if runtime.GOOS == "darwin" {
		fmt.Fprintf(&b, "pressure %s, %d%% free, GPU %d MiB in use", pressureWord(r.pressure), r.freePct, r.others[darwinRow])
		return b.String()
	}
	fmt.Fprintf(&b, "others hold %d MiB on the minds' cards", r.total())
	var parts []string
	for _, p := range sortedPids(r.others) {
		parts = append(parts, fmt.Sprintf("%s %d", r.name(p), r.others[p]))
	}
	if len(parts) > 0 {
		fmt.Fprintf(&b, " (%s)", strings.Join(parts, ", "))
	}
	return b.String()
}

func pressureWord(p int) string {
	switch p {
	case 1:
		return "normal"
	case 2:
		return "warn"
	case 4:
		return "critical"
	}
	return fmt.Sprint(p)
}

// mindAdapters are the cards the running minds are laid on.
func (s *Supervisor) mindAdapters() []gpusense.Adapter {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	return s.mindAdaptersLocked()
}

func (s *Supervisor) mindAdaptersLocked() []gpusense.Adapter {
	seen := map[int]bool{}
	var out []gpusense.Adapter
	for _, m := range s.minds.m {
		if m.Phase == "ended" {
			continue
		}
		for _, c := range m.Cards {
			if seen[c] {
				continue
			}
			seen[c] = true
			if ad, ok := adapterOf(s.minds.pic.Adapters, c); ok {
				out = append(out, ad)
			}
		}
	}
	if len(out) == 0 && len(s.minds.pic.Adapters) > 0 {
		out = append(out, s.minds.pic.Adapters...)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Index < out[j].Index })
	return out
}

// defaultManualYieldHold is the default minimum hold window for a standalone
// pre-emptive yield (POST /engine/v1/yield with no hold_s and no pid): long
// enough for a heavy game to launch and allocate VRAM, after which auto-yield
// keeps minds off the card until the game exits.
const defaultManualYieldHold = 90 * time.Second

// YieldAsk is POST /engine/v1/yield: force an immediate pre-emptive GPU yield
// (or release an active manual yield when Release is true).
type YieldAsk struct {
	Reason   string `json:"reason,omitempty"`
	HoldS    int    `json:"hold_s,omitempty"`
	Pid      int    `json:"pid,omitempty"`
	SkipSave bool   `json:"skip_save,omitempty"`
	Release  bool   `json:"release,omitempty"`
}

// YieldResult is the JSON response for GET / POST / DELETE /engine/v1/yield.
type YieldResult struct {
	Status      string    `json:"status"` // "yielded" | "released" | "idle"
	Away        bool      `json:"away"`
	Manual      bool      `json:"manual"`
	Reason      string    `json:"reason,omitempty"`
	Stopped     []string  `json:"stopped,omitempty"`
	Minds       []string  `json:"minds,omitempty"`
	AlreadyAway bool      `json:"already_away,omitempty"`
	HeldUntil   time.Time `json:"held_until,omitempty"`
	WatchPID    int       `json:"watch_pid,omitempty"`
	YieldedAt   time.Time `json:"yielded_at,omitempty"`
	ElapsedMs   int64     `json:"elapsed_ms,omitempty"`
}

type manualYieldState struct {
	reason    string
	cards     []gpusense.Adapter
	base      map[int]int
	memBase   int
	minds     []string
	startedAt time.Time
	holdUntil time.Time
	watchPID  int
	released  bool
}

func (m *manualYieldState) active(now time.Time) bool {
	if m == nil || m.released {
		return false
	}
	if !m.holdUntil.IsZero() && now.Before(m.holdUntil) {
		return true
	}
	if m.watchPID > 0 && lifecycle.PidAlive(m.watchPID) {
		return true
	}
	return false
}

func mergeNames(a, b []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range a {
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	for _, s := range b {
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Strings(out)
	return out
}

func (s *Supervisor) yieldWakeCh() <-chan struct{} {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	if s.minds.yieldWake == nil {
		s.minds.yieldWake = make(chan struct{}, 1)
	}
	return s.minds.yieldWake
}

func (s *Supervisor) pokeMindYield() {
	s.minds.mu.Lock()
	if s.minds.yieldWake == nil {
		s.minds.yieldWake = make(chan struct{}, 1)
	}
	ch := s.minds.yieldWake
	s.minds.mu.Unlock()
	select {
	case ch <- struct{}{}:
	default:
	}
}

// YieldStatus reports whether minds are currently yielded (manually or by auto-yield).
func (s *Supervisor) YieldStatus() YieldResult {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	res := YieldResult{
		Status: "idle",
		Away:   s.minds.away,
	}
	if s.minds.away {
		res.Status = "yielded"
		res.Reason = s.minds.awayReason
		res.Minds = append([]string(nil), s.minds.awayMinds...)
		res.YieldedAt = s.minds.awaySince
	}
	if my := s.minds.manualYield; my != nil && !my.released {
		res.Manual = true
		res.Reason = my.reason
		res.Minds = append([]string(nil), my.minds...)
		res.HeldUntil = my.holdUntil
		res.WatchPID = my.watchPID
		res.YieldedAt = my.startedAt
	}
	return res
}

// YieldNow forces an immediate, synchronous GPU yield before a heavy app or game
// launches. It stops all running minds (waiting until llama-server exits so VRAM
// is actually free before returning), pauses any single-model server, marks
// minds away so incoming calls get 503 minds_away instead of reloading VRAM, and
// holds until hold_s elapses and/or watch pid exits before handing off to
// auto-yield (or restoring if the card is clear).
func (s *Supervisor) YieldNow(ctx context.Context, ask YieldAsk) YieldResult {
	if ask.Release {
		return s.ReleaseYield(ctx)
	}
	t0 := time.Now()
	reason := strings.TrimSpace(ask.Reason)
	if reason == "" {
		reason = "manual yield"
	}
	var hold time.Duration
	switch {
	case ask.HoldS > 0:
		hold = time.Duration(ask.HoldS) * time.Second
	case ask.Pid <= 0:
		hold = defaultManualYieldHold
	}
	var holdUntil time.Time
	if hold > 0 {
		holdUntil = t0.Add(hold)
	}

	s.minds.mu.Lock()
	alreadyAway := s.minds.away
	var running []string
	for n, m := range s.minds.m {
		if m.Phase != "ended" {
			running = append(running, n)
		}
	}
	sort.Strings(running)
	cards := s.mindAdaptersLocked()
	s.minds.away = true
	if s.minds.manualYield == nil || s.minds.manualYield.released {
		s.minds.manualYield = &manualYieldState{
			reason:    reason,
			cards:     cards,
			minds:     append([]string(nil), running...),
			startedAt: t0,
			holdUntil: holdUntil,
			watchPID:  ask.Pid,
		}
	} else {
		my := s.minds.manualYield
		my.minds = mergeNames(my.minds, running)
		if len(my.cards) == 0 {
			my.cards = cards
		}
		if reason != "" {
			my.reason = reason
		}
		if !holdUntil.IsZero() && holdUntil.After(my.holdUntil) {
			my.holdUntil = holdUntil
		}
		if ask.Pid > 0 {
			my.watchPID = ask.Pid
		}
		my.released = false
	}
	s.minds.mu.Unlock()

	if len(running) > 0 {
		s.logf("yield (manual): giving way immediately to %s; stopping %s (skip_save=%v)", reason, strings.Join(running, ", "), ask.SkipSave)
		for _, n := range running {
			_ = s.stopMind(n, ask.SkipSave)
		}
	} else {
		s.logf("yield (manual): holding GPU clear for %s (no running minds; hold=%s pid=%d)", reason, hold, ask.Pid)
	}

	// If single-model local mode is also loaded, put it to sleep synchronously too.
	if s.yieldState().loaded {
		s.SleepBy(true)
	}

	// Capture a fresh VRAM baseline of other apps after our minds exited so
	// auto-yield detects the game's upcoming VRAM allocation once the hold ends.
	if s.cfg.Yield != nil {
		newOS := s.cfg.Yield.OS
		if newOS == nil {
			newOS = yield.NewOS
		}
		o := newOS()
		after := s.readMindYield(ctx, o, cards, nil)
		o.Close()
		if after.ok {
			s.minds.mu.Lock()
			if my := s.minds.manualYield; my != nil && my.base == nil {
				my.base = after.others
				my.memBase = after.freePct
			}
			s.minds.mu.Unlock()
		}
		s.pokeMindYield()
	} else {
		s.ensureManualYieldWatcher()
	}

	elapsed := time.Since(t0)
	if len(running) > 0 {
		s.logf("yield (manual): freed GPU for %s in %.2fs", reason, elapsed.Seconds())
	}

	res := s.YieldStatus()
	res.Stopped = running
	res.AlreadyAway = alreadyAway && len(running) == 0
	res.ElapsedMs = elapsed.Milliseconds()
	return res
}

// ReleaseYield lifts an active manual or auto yield immediately and wakes restoration.
func (s *Supervisor) ReleaseYield(ctx context.Context) YieldResult {
	t0 := time.Now()
	s.minds.mu.Lock()
	my := s.minds.manualYield
	if my == nil {
		away := s.minds.away
		reason := s.minds.awayReason
		minds := append([]string(nil), s.minds.awayMinds...)
		if away {
			s.minds.forceRelease = true
		}
		s.minds.mu.Unlock()
		if away {
			s.logf("yield (minds): force-released via API (%s)", reason)
			s.pokeMindYield()
		}
		return YieldResult{
			Status:    "released",
			Away:      away,
			Reason:    reason,
			Minds:     minds,
			ElapsedMs: time.Since(t0).Milliseconds(),
		}
	}
	my.released = true
	minds := append([]string(nil), my.minds...)
	reason := my.reason
	s.minds.mu.Unlock()

	s.logf("yield (manual): released (%s)", reason)

	if s.cfg.Yield != nil {
		s.pokeMindYield()
	} else {
		s.restoreManualMinds(ctx, minds)
	}

	return YieldResult{
		Status:    "released",
		Away:      s.MindsAway(),
		Manual:    false,
		Reason:    reason,
		Minds:     minds,
		ElapsedMs: time.Since(t0).Milliseconds(),
	}
}

func (s *Supervisor) restoreManualMinds(ctx context.Context, names []string) {
	s.minds.mu.Lock()
	s.minds.manualYield = nil
	s.minds.mu.Unlock()
	for _, n := range names {
		if _, err := s.StartMind(ctx, MindAsk{Name: n}); err != nil {
			s.logf("yield (manual): %s not restored: %v", n, err)
		}
	}
	s.setMindsAway(false)
}

// ensureManualYieldWatcher handles hold expiration / watchPID exit when the
// engine was started without --yield-to-games (so mindYieldLoop is not running).
func (s *Supervisor) ensureManualYieldWatcher() {
	s.minds.mu.Lock()
	if s.minds.manualLoop {
		s.minds.mu.Unlock()
		return
	}
	s.minds.manualLoop = true
	s.minds.mu.Unlock()

	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		defer func() {
			s.minds.mu.Lock()
			s.minds.manualLoop = false
			s.minds.mu.Unlock()
		}()
		t := time.NewTicker(500 * time.Millisecond)
		defer t.Stop()
		wake := s.yieldWakeCh()
		for {
			s.minds.mu.Lock()
			my := s.minds.manualYield
			if my == nil {
				s.minds.mu.Unlock()
				return
			}
			active := my.active(time.Now())
			minds := append([]string(nil), my.minds...)
			reason := my.reason
			s.minds.mu.Unlock()
			if !active {
				s.logf("yield (manual): hold ended (%s); restoring %s", reason, strings.Join(minds, ", "))
				s.restoreManualMinds(s.root, minds)
				return
			}
			select {
			case <-s.root.Done():
				return
			case <-wake:
			case <-t.C:
			}
		}
	}()
}

func (s *Supervisor) readMindYield(ctx context.Context, o yield.OS, cards []gpusense.Adapter, except []yield.Launch) mindYieldReading {
	src := probe.OSSources{}
	r := mindYieldReading{others: map[int]int{}, names: map[int]string{}}
	if runtime.GOOS == "darwin" {
		r.pressure, r.freePct = probe.PressureLevel(ctx, src), probe.MemoryLevel(ctx, src)
		var mib int
		mib, r.ok = gpusense.DarwinInUseMiB(ctx, src)
		r.others[darwinRow] = mib
		return r
	}
	if len(cards) == 0 {
		return r
	}
	procs := s.cfg.Yield.Procs
	if procs == nil {
		procs = func(ctx context.Context, as []gpusense.Adapter) []gpusense.Process {
			ps, _ := gpusense.Procs(ctx, src, as)
			return ps
		}
	}
	var ps []gpusense.Process
	// the read may open the card's device (NVML, nvidia-smi): our own open, kept from every Opens
	// watch by the one gate
	host.Own(func() { ps = procs(ctx, cards) })
	on := map[int]bool{}
	for _, a := range cards {
		on[a.Index] = true
	}
	skip := s.yieldExcluded(o, except)
	for _, p := range ps {
		if !on[p.Adapter] || skip(p.PID, p.Name) {
			continue
		}
		r.others[p.PID] += p.DedicatedMiB
		r.names[p.PID] = p.Name
	}
	r.ok = true
	return r
}

func splitMindLaunches(all []yield.Launch, except map[string]bool) (games, skipped []yield.Launch) {
	for _, l := range all {
		if l.AppID != "" && except[l.AppID] {
			skipped = append(skipped, l)
		} else {
			games = append(games, l)
		}
	}
	return games, skipped
}

// mindYieldLoop runs while the engine runs, with yield on.
func (s *Supervisor) mindYieldLoop() {
	y := s.cfg.Yield
	every, grace, steady, floor := time.Second, 15*time.Second, 60*time.Second, 128
	if y.Every > 0 {
		every = y.Every
	}
	if y.Policy.Grace > 0 {
		grace = y.Policy.Grace
	}
	if y.Policy.Steady > 0 {
		steady = y.Policy.Steady
	}
	if y.Policy.Floor > 0 {
		floor = y.Policy.Floor
	}
	bigJump := floor
	if y.MinNewMiB > bigJump {
		bigJump = y.MinNewMiB
	}
	if bigJump < 512 {
		bigJump = 512
	}
	exceptIDs := map[string]bool{}
	for _, id := range y.Except {
		if id = strings.TrimSpace(id); id != "" {
			exceptIDs[id] = true
		}
	}
	newOS := y.OS
	if newOS == nil {
		newOS = yield.NewOS
	}
	o := newOS()
	defer o.Close()
	watcher, hasWatcher := o.(yield.Watcher)
	var words yield.Words
	defer func() { words.Release() }()
	armWatch := func(cs []gpusense.Adapter) {
		if len(cs) == 1 && cs[0].PCI != "" {
			o.Adapter(cs[0].PCI)
		}
		if !hasWatcher {
			return
		}
		if noder, ok := o.(yield.Noder); ok && words.Stop != nil && words.Set == noder.NodeSet() {
			return
		}
		words.Release()
		words = watcher.Watch()
	}

	memDrop := unifiedMemDropPct
	darwin := runtime.GOOS == "darwin"
	// watchdog for silence: no platform raises an event when another program takes card memory, so
	// the minds' reading is taken each second (a clock by necessity); launcher and GPU-open events
	// wake this loop immediately without waiting for the ticker.
	t := time.NewTicker(every)
	defer t.Stop()
	var (
		cards       []gpusense.Adapter // the cards watched: the running minds', kept while they are away
		base        map[int]int        // per program, what it held when the minds were last all ready
		baseOpeners map[int]string     // processes already holding the GPU device open at baseline
		memBase     int                // macOS: the free level then
		oursMiB     int                // macOS: what the minds held on the GPU, read across their stop
		oursPct     int                // and so of the memory, in points of the free level
		held        map[int]int        // with the minds away: the readings their coming back is set against
		away        []string
		since       time.Time // the readings have said "gone" or "steady" since
		waitMove    bool      // a mind did not fit beside it: try again once the readings move
		requireGone bool      // game / opener / manual yield: wait for game to exit, never lay beside a paused game
		openerPID   int       // specific PID that triggered a GPU-open yield (0 for launcher / VRAM / manual yields)
		said        string    // the last "gone" or "steady" said, so a flicker is not said again
		strikes     int
		reason      string
		yieldedAt   time.Time
	)
	ctx := s.root
	wake := s.yieldWakeCh()
	for {
		wokeByOpen := false
		select {
		case <-ctx.Done():
			return
		case <-wake:
		case <-words.Launches:
		case <-words.Opens:
			wokeByOpen = true
		case <-t.C:
		}

		// Check for an active or newly released manual yield (POST/DELETE /engine/v1/yield),
		// or a force-release of an active auto-yield.
		s.minds.mu.Lock()
		my := s.minds.manualYield
		forceRel := s.minds.forceRelease
		s.minds.forceRelease = false
		var (
			hasManual  bool
			myReleased bool
			myActive   bool
			myMinds    []string
			myCards    []gpusense.Adapter
			myBase     map[int]int
			myMemBase  int
			myReason   string
			myStart    time.Time
		)
		if my != nil {
			hasManual = true
			myReleased = my.released
			myActive = my.active(time.Now())
			myMinds = append([]string(nil), my.minds...)
			myCards = append([]gpusense.Adapter(nil), my.cards...)
			if my.base != nil {
				myBase = map[int]int{}
				for k, v := range my.base {
					myBase[k] = v
				}
			}
			myMemBase = my.memBase
			myReason = my.reason
			myStart = my.startedAt
			if myReleased || !myActive {
				s.minds.manualYield = nil
			}
		}
		s.minds.mu.Unlock()

		if forceRel && !hasManual && away != nil {
			if len(away) == 0 {
				away, base, strikes, requireGone, openerPID = nil, nil, 0, false, 0
				s.setMindsAway(false)
				continue
			}
			s.logf("yield (minds): force-released (%s); laying %s again", reason, strings.Join(away, ", "))
			var left []string
			for _, n := range away {
				if _, err := s.StartMind(ctx, MindAsk{Name: n}); err != nil {
					s.logf("yield (minds): %s not laid after force-release: %v", n, err)
					left = append(left, n)
				}
			}
			if len(left) > 0 {
				away, since, waitMove, said = left, time.Time{}, true, ""
				s.setMindsAwayInfo(true, reason, left, yieldedAt)
				s.logf("yield (minds): %s wait for the readings to move", strings.Join(left, ", "))
				continue
			}
			away, base, strikes, since, waitMove, requireGone, openerPID, said = nil, nil, 0, time.Time{}, false, false, 0, ""
			s.setMindsAway(false)
			continue
		}

		if hasManual {
			if len(myMinds) > 0 {
				away = mergeNames(away, myMinds)
			}
			if len(cards) == 0 && len(myCards) > 0 {
				cards = myCards
			}
			if base == nil && myBase != nil {
				base, memBase = myBase, myMemBase
			}
			if held == nil && base != nil {
				held = base
			}
			if myReason != "" {
				reason = myReason
			}
			if yieldedAt.IsZero() && !myStart.IsZero() {
				yieldedAt = myStart
			}

			if myActive {
				// Still inside the manual hold window (or watched PID is alive).
				since, waitMove, said = time.Time{}, false, ""
				continue
			}

			if myReleased {
				// Caller explicitly released the manual yield: restore immediately
				// without waiting for the auto-yield steady timer.
				if len(away) == 0 {
					away, base, strikes = nil, nil, 0
					s.setMindsAway(false)
					continue
				}
				s.logf("yield (minds): manual yield released (%s); laying %s again", reason, strings.Join(away, ", "))
				var left []string
				for _, n := range away {
					if _, err := s.StartMind(ctx, MindAsk{Name: n}); err != nil {
						s.logf("yield (minds): %s not laid after release: %v", n, err)
						left = append(left, n)
					}
				}
				if len(left) > 0 {
					away, since, waitMove, said = left, time.Time{}, true, ""
					s.logf("yield (minds): %s wait for the readings to move", strings.Join(left, ", "))
					continue
				}
				away, base, strikes, since, waitMove, requireGone, said = nil, nil, 0, time.Time{}, false, false, ""
				s.setMindsAway(false)
				continue
			}

			// Manual hold expired (or watched PID exited): hand off to card watch.
			// Keep requireGone=true so a paused game holding steady VRAM never
			// causes minds to reload beside it mid-session.
			if len(away) == 0 {
				// No minds were running when YieldNow was called; release away flag
				// once the card has no elevated newcomer VRAM.
				if len(cards) == 0 || base == nil {
					away, base, strikes, requireGone = nil, nil, 0, false
					s.setMindsAway(false)
					continue
				}
				r := s.readMindYield(ctx, o, cards, nil)
				if !r.ok || within(r.others, base, floor/2) {
					s.logf("yield (minds): manual hold over (%s); card clear", reason)
					away, base, strikes, requireGone = nil, nil, 0, false
					s.setMindsAway(false)
					continue
				}
				s.logf("yield (minds): manual hold over (%s); another program holds the card (%s), staying away", reason, r)
				away = []string{} // non-nil empty slice keeps away watch active until card clears
			} else {
				s.logf("yield (minds): manual hold over (%s); handing off %s to card watch", reason, strings.Join(away, ", "))
			}
			since, waitMove, requireGone, said = time.Time{}, false, true, ""
		}

		if away == nil {
			ready, running := s.mindsReady()
			if len(running) == 0 || !ready {
				base, baseOpeners, strikes = nil, nil, 0 // nothing laid, or a mind is loading: no baseline yet
				continue
			}
			games, except := splitMindLaunches(o.Launches(), exceptIDs)
			skip := s.yieldExcluded(o, except)
			if base == nil {
				cards = s.mindAdapters()
				armWatch(cards)
				r := s.readMindYield(ctx, o, cards, except)
				if !r.ok {
					continue
				}
				base, memBase = r.others, r.freePct
				baseOpeners = o.Openers(func(pid int) bool { return skip(pid, "") })
				if len(games) == 0 && (!darwin || r.pressure < 4) {
					what := fmt.Sprintf("a game launches, a new app opens the GPU, or another program holds %d MiB more on them", floor)
					if darwin {
						what = fmt.Sprintf("a game launches, pressure critical, at %d%% free or under, or %d MiB more on the GPU", memBase-memDrop, floor)
					}
					watchNote := ""
					if words.Set != "" {
						watchNote = " [" + words.Set + "]"
					}
					s.logf("yield (minds): watching %s%s; %s; gives way when %s", cardWords(cards), watchNote, r, what)
					continue
				}
				// laid into an active game or critical pressure: check immediately below
			}

			why := ""
			fastStop := false
			gameYield := false
			triggerOpenerPID := 0

			// 1. Instant launcher game detection (Steam / Lutris / umu / registry.vdf):
			//    0 strikes, skip slow KV dump so VRAM is free before the game allocates.
			if len(games) > 0 {
				why = "game " + games[0].Label()
				fastStop, gameYield = true, true
			}

			// 2. Instant GPU device open detection (Linux inotify on /dev/nvidiaN, /dev/dri/renderD*):
			//    catches direct Wine / Proton / non-Steam games (like GTA VI) the millisecond
			//    they touch the GPU, before they allocate gigabytes of VRAM.
			if why == "" && !darwin {
				openers := o.Openers(func(pid int) bool { return skip(pid, "") })
				newPID, newName := 0, ""
				for _, pid := range sortedMapKeys(openers) {
					name := openers[pid]
					if _, existed := baseOpeners[pid]; existed || skip(pid, name) {
						continue
					}
					newPID, newName = pid, name
					break
				}
				if newPID > 0 {
					// Brief 50 ms settle when woken by inotify so transient probes
					// that open and immediately close the device node never false-trigger.
					if wokeByOpen {
						select {
						case <-ctx.Done():
							return
						case <-time.After(50 * time.Millisecond):
						}
						again := o.Openers(func(pid int) bool { return skip(pid, "") })
						if _, stillOpen := again[newPID]; !stillOpen {
							newPID = 0
						}
					}
					if newPID > 0 {
						label := fmt.Sprintf("pid %d", newPID)
						if newName != "" {
							label = fmt.Sprintf("%s (pid %d)", newName, newPID)
						}
						why = label + " opened the GPU"
						fastStop, gameYield, triggerOpenerPID = true, true, newPID
					}
				}
			}

			// 3. VRAM / memory pressure fallback (Windows non-Steam, macOS unified memory,
			//    or an already-open process ramping up VRAM).
			var r mindYieldReading
			if why == "" {
				r = s.readMindYield(ctx, o, cards, except)
				if !r.ok {
					continue
				}
				switch {
				case darwin && r.pressure >= 4:
					why = "memory pressure " + pressureWord(r.pressure)
					fastStop = true
				case darwin && r.freePct > 0 && r.freePct <= memBase-memDrop:
					why = fmt.Sprintf("memory: %d%% free, was %d%%", r.freePct, memBase)
				default:
					for _, pid := range sortedPids(r.others) {
						if g := r.others[pid] - base[pid]; g > floor {
							why = fmt.Sprintf("%s, which took %d MiB on %s", r.name(pid), g, map[bool]string{true: "the GPU", false: "the card"}[darwin])
							if g >= bigJump {
								fastStop, gameYield = true, true
							}
							break
						}
					}
				}
			}
			if why == "" {
				strikes = 0
				continue
			}
			// Small non-game VRAM bumps require 2 readings in a row; game launches,
			// GPU device opens, and large VRAM jumps yield immediately on strike 1.
			if !fastStop {
				if strikes++; strikes < 2 {
					continue
				}
			}
			strikes, reason, yieldedAt = 0, why, time.Now()
			s.setMindsAwayInfo(true, why, running, yieldedAt)
			if fastStop {
				s.logf("yield (minds): giving way immediately to %s; fast-stopping %s (skip_save=true)", why, strings.Join(running, ", "))
			} else {
				s.logf("yield (minds): giving way to %s (%s); stopping %s, slots kept", why, r, strings.Join(running, ", "))
			}
			for _, n := range running {
				_ = s.stopMind(n, fastStop)
			}
			after := s.readMindYield(ctx, o, cards, except)
			if darwin && r.ok {
				oursMiB = max(r.others[darwinRow]-after.others[darwinRow], 0)
				// the minds' share of the memory is what they wired for the GPU (weights, cache): the
				// free level lags a stop by seconds, and the others move it meanwhile
				if hw, err := s.Hardware(ctx, false); err == nil && hw.RAMTotalMiB > 0 {
					oursPct = oursMiB * 100 / hw.RAMTotalMiB
				}
				base = map[int]int{darwinRow: base[darwinRow] - oursMiB}
			}
			held, away, since, waitMove, requireGone, openerPID, said = after.others, running, time.Time{}, false, gameYield, triggerOpenerPID, ""
			s.logf("yield (minds): gave way in %.2f s; now %s", time.Since(yieldedAt).Seconds(), after)
			continue
		}
		games, except := splitMindLaunches(o.Launches(), exceptIDs)
		if len(games) > 0 {
			since = time.Time{}
			continue
		}
		skip := s.yieldExcluded(o, except)
		r := s.readMindYield(ctx, o, cards, except)
		if !r.ok {
			continue
		}
		// Only wait on the specific PID that triggered a GPU-open yield, never on
		// unrelated desktop apps (like Discord or browsers) opened mid-game.
		// If a non-launcher opener stays below floor MiB past Grace, treat it as a
		// lightweight desktop app rather than deadlocking restore indefinitely.
		if openerPID > 0 && !darwin {
			openers := o.Openers(func(pid int) bool { return skip(pid, "") })
			if _, stillOpen := openers[openerPID]; stillOpen {
				if time.Since(yieldedAt) < grace || r.others[openerPID]-base[openerPID] > floor {
					since = time.Time{}
					continue
				}
				s.logf("yield (minds): %s stayed under %d MiB after %s; no longer blocking restore", reason, floor, grace)
				openerPID = 0
			} else {
				openerPID = 0
			}
		}
		memOK := !darwin || (r.pressure < 4 && (r.freePct == 0 || r.freePct-oursPct >= memBase-memDrop/2))
		gone := memOK && within(r.others, base, floor)
		still := memOK && within(r.others, held, floor/2) && within(held, r.others, floor/2)
		if !still {
			held, waitMove = r.others, false // the readings moved: steady is counted again from here
		}
		if !gone && (requireGone || !still || waitMove) {
			since = time.Time{}
			continue
		}
		waitDur := steady
		if gone {
			waitDur = grace
		}
		if since.IsZero() {
			since = time.Now()
			if gone && said != "gone" {
				s.logf("yield (minds): %s is over (%s); coming back after %s", reason, r, waitDur)
				said = "gone"
			} else if !gone && said != "steady" {
				s.logf("yield (minds): %s holds steady (%s); laying the minds beside it after %s steady", reason, r, waitDur)
				said = "steady"
			}
			continue
		}
		if time.Since(since) < waitDur {
			continue
		}
		how := "back"
		if !gone {
			how = "beside it"
		}
		s.logf("yield (minds): %s after %.1f s away; laying %s again", how, time.Since(yieldedAt).Seconds(), strings.Join(away, ", "))
		var left []string
		for _, n := range away {
			if _, err := s.StartMind(ctx, MindAsk{Name: n}); err != nil {
				s.logf("yield (minds): %s not laid %s: %v", n, how, err)
				left = append(left, n)
			}
		}
		if len(left) > 0 {
			away, since, waitMove = left, time.Time{}, true
			s.setMindsAwayInfo(true, reason, left, yieldedAt)
			s.logf("yield (minds): %s wait for the readings to move", strings.Join(left, ", "))
			continue
		}
		s.logf("yield (minds): %s laid again %.1f s after the way was clear", strings.Join(away, ", "), time.Since(since).Seconds()-waitDur.Seconds())
		away, base, strikes, requireGone, openerPID = nil, nil, 0, false, 0
		s.setMindsAway(false)
	}
}

// MindsAway says the minds gave way to another program's use of their card
// and are not back yet: a call that would lay or wake a mind meanwhile is
// told so (the caller tries again), and only the give-way's own coming back
// lays them.
func (s *Supervisor) MindsAway() bool {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	return s.minds.away
}

func (s *Supervisor) setMindsAway(on bool) {
	s.minds.mu.Lock()
	s.minds.away = on
	if !on {
		s.minds.awayReason = ""
		s.minds.awayMinds = nil
		s.minds.awaySince = time.Time{}
		s.minds.forceRelease = false
	}
	s.minds.mu.Unlock()
}

func (s *Supervisor) setMindsAwayInfo(on bool, reason string, minds []string, since time.Time) {
	s.minds.mu.Lock()
	s.minds.away = on
	if on {
		s.minds.awayReason = reason
		s.minds.awayMinds = append([]string(nil), minds...)
		s.minds.awaySince = since
	} else {
		s.minds.awayReason = ""
		s.minds.awayMinds = nil
		s.minds.awaySince = time.Time{}
		s.minds.forceRelease = false
	}
	s.minds.mu.Unlock()
}

// within says every program in a holds no more than tol MiB over what it held in b.
func within(a, b map[int]int, tol int) bool {
	for pid, v := range a {
		if v-b[pid] > tol {
			return false
		}
	}
	return true
}

func sortedPids(m map[int]int) []int {
	var ps []int
	for p := range m {
		ps = append(ps, p)
	}
	sort.Ints(ps)
	return ps
}

func sortedMapKeys(m map[int]string) []int {
	var ps []int
	for p := range m {
		ps = append(ps, p)
	}
	sort.Ints(ps)
	return ps
}

func cardWords(cards []gpusense.Adapter) string {
	if runtime.GOOS == "darwin" {
		return "the GPU"
	}
	var ws []string
	for _, a := range cards {
		ws = append(ws, fmt.Sprintf("card %d (%s)", a.Index, a.Name))
	}
	if len(ws) == 0 {
		return "no card"
	}
	return strings.Join(ws, ", ")
}

// mindsReady lists the running minds and says whether every one of them is ready.
func (s *Supervisor) mindsReady() (bool, []string) {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	var names []string
	ready := true
	for n, m := range s.minds.m {
		if m.Phase == "ended" {
			continue
		}
		names = append(names, n)
		ready = ready && m.Phase == "ready"
	}
	sort.Strings(names)
	return ready, names
}
