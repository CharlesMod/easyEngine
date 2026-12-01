package run

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/CharlesMod/easyEngine/host"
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
	sort.Slice(out, func(i, j int) bool { return out[i].Index < out[j].Index })
	return out
}

func (s *Supervisor) readMindYield(ctx context.Context, o yield.OS, cards []gpusense.Adapter) mindYieldReading {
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
	skip := s.yieldExcluded(o, nil)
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

// mindYieldLoop runs while the engine runs, with yield on.
func (s *Supervisor) mindYieldLoop() {
	y := s.cfg.Yield
	every, steady, floor := time.Second, 60*time.Second, 128
	if y.Every > 0 {
		every = y.Every
	}
	if y.Policy.Steady > 0 {
		steady = y.Policy.Steady
	}
	if y.Policy.Floor > 0 {
		floor = y.Policy.Floor
	}
	newOS := y.OS
	if newOS == nil {
		newOS = yield.NewOS
	}
	o := newOS()
	defer o.Close()
	memDrop := unifiedMemDropPct
	darwin := runtime.GOOS == "darwin"
	// watchdog for silence: no platform raises an event when another program takes card memory, so
	// the minds' reading is taken each second (a clock by necessity)
	t := time.NewTicker(every)
	defer t.Stop()
	var (
		cards     []gpusense.Adapter // the cards watched: the running minds', kept while they are away
		base      map[int]int        // per program, what it held when the minds were last all ready
		memBase   int                // macOS: the free level then
		oursMiB   int                // macOS: what the minds held on the GPU, read across their stop
		oursPct   int                // and so of the memory, in points of the free level
		held      map[int]int        // with the minds away: the readings their coming back is set against
		away      []string
		since     time.Time // the readings have said "gone" or "steady" since
		waitMove  bool      // a mind did not fit beside it: try again once the readings move
		said      string    // the last "gone" or "steady" said, so a flicker is not said again
		strikes   int
		reason    string
		yieldedAt time.Time
	)
	ctx := s.root
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		if away == nil {
			ready, running := s.mindsReady()
			if len(running) == 0 || !ready {
				base, strikes = nil, 0 // nothing laid, or a mind is loading: no baseline yet
				continue
			}
			if base == nil {
				cards = s.mindAdapters()
				r := s.readMindYield(ctx, o, cards)
				if !r.ok {
					continue
				}
				base, memBase = r.others, r.freePct
				if !darwin || r.pressure < 4 {
					what := fmt.Sprintf("another program holds %d MiB more on them", floor)
					if darwin {
						what = fmt.Sprintf("pressure critical, at %d%% free or under, or %d MiB more on the GPU", memBase-memDrop, floor)
					}
					s.logf("yield (minds): watching %s; %s; gives way when %s", cardWords(cards), r, what)
					continue
				}
				// laid into critical pressure: these readings stand for what the minds came back to,
				// and the pressure itself makes them give way (below)
			}
			r := s.readMindYield(ctx, o, cards)
			if !r.ok {
				continue
			}
			why := ""
			switch {
			case darwin && r.pressure >= 4:
				why = "memory pressure " + pressureWord(r.pressure)
			case darwin && r.freePct > 0 && r.freePct <= memBase-memDrop:
				why = fmt.Sprintf("memory: %d%% free, was %d%%", r.freePct, memBase)
			default:
				for _, pid := range sortedPids(r.others) {
					if g := r.others[pid] - base[pid]; g > floor {
						why = fmt.Sprintf("%s, which took %d MiB on %s", r.name(pid), g, map[bool]string{true: "the GPU", false: "the card"}[darwin])
						break
					}
				}
			}
			if why == "" {
				strikes = 0
				continue
			}
			if strikes++; strikes < 2 { // two readings in a row: a short-lived spike is not another program's use
				continue
			}
			strikes, reason, yieldedAt = 0, why, time.Now()
			s.logf("yield (minds): giving way to %s (%s); stopping %s, slots kept", why, r, strings.Join(running, ", "))
			for _, n := range running {
				s.StopMind(n)
			}
			after := s.readMindYield(ctx, o, cards)
			if darwin {
				oursMiB = max(r.others[darwinRow]-after.others[darwinRow], 0)
				// the minds' share of the memory is what they wired for the GPU (weights, cache): the
				// free level lags a stop by seconds, and the others move it meanwhile
				if hw, err := s.Hardware(ctx, false); err == nil && hw.RAMTotalMiB > 0 {
					oursPct = oursMiB * 100 / hw.RAMTotalMiB
				}
				base = map[int]int{darwinRow: base[darwinRow] - oursMiB}
			}
			held, away, since, waitMove, said = after.others, running, time.Time{}, false, ""
			s.setMindsAway(true)
			s.logf("yield (minds): gave way in %.1f s; now %s", time.Since(yieldedAt).Seconds(), after)
			continue
		}
		r := s.readMindYield(ctx, o, cards)
		if !r.ok {
			continue
		}
		memOK := !darwin || (r.pressure < 4 && (r.freePct == 0 || r.freePct-oursPct >= memBase-memDrop/2))
		gone := memOK && within(r.others, base, floor/2)
		still := memOK && within(r.others, held, floor/2) && within(held, r.others, floor/2)
		if !still {
			held, waitMove = r.others, false // the readings moved: steady is counted again from here
		}
		if !gone && (!still || waitMove) {
			since = time.Time{}
			continue
		}
		if since.IsZero() {
			since = time.Now()
			if gone && said != "gone" {
				s.logf("yield (minds): %s is over (%s); coming back after %s steady", reason, r, steady)
				said = "gone"
			} else if !gone && said != "steady" {
				s.logf("yield (minds): %s holds steady (%s); laying the minds beside it after %s steady", reason, r, steady)
				said = "steady"
			}
			continue
		}
		if time.Since(since) < steady {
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
			s.logf("yield (minds): %s wait for the readings to move", strings.Join(left, ", "))
			continue
		}
		s.logf("yield (minds): %s laid again %.1f s after the way was clear", strings.Join(away, ", "), time.Since(since).Seconds()-steady.Seconds())
		away, base, strikes = nil, nil, 0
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
