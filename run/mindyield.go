package run

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
)

// The minds give way on a Mac (Apple silicon), where the GPU's memory is the machine's own and
// "the card is wanted" means the person's own work wants the memory or the GPU. The engine's own
// yield (yield.go) watches the engine's own model server only; this watches the minds laid by
// `serve --minds` and POST /engine/v1/minds, with --yield-to-games on.
//
// Two readings, once a second (the yield's own period, Every), each a sysctl or ioreg run, set
// against what they were when the minds were last all ready (a Mac that runs at pressure "warn"
// with its person's own apps and a model laid is not, by that, asking for anything):
//   - memory: macOS's pressure level (kern.memorystatus_vm_pressure_level: 1 normal, 2 warn,
//     4 critical) at critical, or its free level (kern.memorystatus_level, memory_pressure's
//     "free percentage") unifiedMemDropPct points or more under what it was ("warn" alone is not
//     asked for: a 16 GB Mac with its person's apps and a 4B laid goes to warn and back by itself);
//   - GPU: the whole GPU's "In use system memory" (IOAccelerator) more than unifiedGPUFloorMiB
//     over what it was (what other programs wired since).
// Two readings in a row that say so make the minds give way: each running mind is stopped with
// its slots saved (StopMind), so its prompt cache is laid back when it comes again.
// It comes again when for Steady the readings, with what the minds held put back in thought,
// would be what they were: the pressure under critical, the free level less the minds' share within
// half the drop of what it was, the GPU at no more than the others held before plus half the
// floor (half: a program that wired a little more than the floor is not "gone" at a flicker).

// unifiedGPUFloorMiB is how much more other programs must wire on the GPU before the minds give
// way: a browser or the window server moves by hundreds of MiB on its own; a game or a GPU
// program by gigabytes.
const unifiedGPUFloorMiB = 1024

// unifiedMemDropPct: points of the free level (of the RAM) the person's work must take, about
// 1.6 GB on a 16 GB Mac, before the minds give way to it.
const unifiedMemDropPct = 10

type mindYieldReading struct {
	pressure int // 1 normal, 2 warn, 4 critical (0 unread)
	freePct  int
	inUse    int // MiB, the whole GPU
	ok       bool
}

func (s *Supervisor) readMindYield(ctx context.Context) mindYieldReading {
	src := probe.OSSources{}
	r := mindYieldReading{pressure: probe.PressureLevel(ctx, src), freePct: probe.MemoryLevel(ctx, src)}
	r.inUse, r.ok = gpusense.DarwinInUseMiB(ctx, src)
	return r
}

func (r mindYieldReading) String() string {
	return fmt.Sprintf("pressure %s, %d%% free, GPU %d MiB in use", pressureWord(r.pressure), r.freePct, r.inUse)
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

// mindYieldLoop runs while the engine runs (darwin, yield on).
func (s *Supervisor) mindYieldLoop() {
	every := time.Second
	steady := 60 * time.Second
	if y := s.cfg.Yield; y != nil {
		if y.Every > 0 {
			every = y.Every
		}
		if y.Policy.Steady > 0 {
			steady = y.Policy.Steady
		}
	}
	gpuFloor, memDrop := unifiedGPUFloorMiB, unifiedMemDropPct
	t := time.NewTicker(every)
	defer t.Stop()
	var (
		base       = -1 // GPU in use when the minds were last all ready
		memBase    int  // the free level then
		othersBase int  // with the minds away: what the others held before
		oursMiB    int  // what the minds held on the GPU, read across their stop
		oursPct    int  // and so of the memory, in points of the free level
		away       []string
		since      time.Time // the readings have said "back" since
		strikes    int
		reason     string
		yieldedAt  time.Time
	)
	ctx := s.root
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		r := s.readMindYield(ctx)
		if !r.ok {
			continue
		}
		if away == nil {
			ready, running := s.mindsReady()
			if len(running) == 0 || !ready {
				base, strikes = -1, 0 // nothing laid, or a mind is loading: no baseline yet
				continue
			}
			if base < 0 {
				base, memBase = r.inUse, r.freePct
				if r.pressure < 4 {
					s.logf("yield (minds): watching; %s; gives way at pressure critical, at %d%% free or under, or %d MiB more on the GPU",
						r, memBase-memDrop, gpuFloor)
					continue
				}
				// laid into critical pressure: these readings stand for what the minds came back to,
				// and the pressure itself makes them give way (below)
			}
			why := ""
			switch {
			case r.pressure >= 4:
				why = "memory pressure " + pressureWord(r.pressure)
			case r.freePct > 0 && r.freePct <= memBase-memDrop:
				why = fmt.Sprintf("memory: %d%% free, was %d%%", r.freePct, memBase)
			case r.inUse-base > gpuFloor:
				why = fmt.Sprintf("another program wired %d MiB on the GPU", r.inUse-base)
			}
			if why == "" {
				strikes = 0
				continue
			}
			if strikes++; strikes < 2 { // two readings in a row: a short-lived spike is not the person's work
				continue
			}
			strikes, reason, yieldedAt = 0, why, time.Now()
			s.logf("yield (minds): giving way to %s (%s); stopping %s, slots kept", why, r, strings.Join(running, ", "))
			for _, n := range running {
				s.StopMind(n)
			}
			after := s.readMindYield(ctx)
			oursMiB = max(r.inUse-after.inUse, 0)
			// the minds' share of the memory is what they wired for the GPU (weights, cache): the
			// free level lags a stop by seconds, and the others move it meanwhile
			if hw, err := s.Hardware(ctx, false); err == nil && hw.RAMTotalMiB > 0 {
				oursPct = oursMiB * 100 / hw.RAMTotalMiB
			}
			othersBase = base - oursMiB
			away, since = running, time.Time{}
			s.logf("yield (minds): gave way in %.1f s; the minds held %d MiB of the GPU and %d%% of the memory; now %s",
				time.Since(yieldedAt).Seconds(), oursMiB, oursPct, after)
			continue
		}
		back := r.pressure < 4 && (r.freePct == 0 || r.freePct-oursPct >= memBase-memDrop/2) && r.inUse-othersBase <= gpuFloor/2
		if !back {
			since = time.Time{}
			continue
		}
		if since.IsZero() {
			since = time.Now()
			s.logf("yield (minds): %s is over (%s); coming back after %s steady", reason, r, steady)
			continue
		}
		if time.Since(since) < steady {
			continue
		}
		s.logf("yield (minds): back after %.1f s away; laying %s again", time.Since(yieldedAt).Seconds(), strings.Join(away, ", "))
		for _, n := range away {
			if _, err := s.StartMind(ctx, MindAsk{Name: n}); err != nil {
				s.logf("yield (minds): %s not laid again: %v", n, err)
			}
		}
		s.logf("yield (minds): %s laid again %.1f s after the way was clear", strings.Join(away, ", "), time.Since(since).Seconds()-steady.Seconds())
		away, base, strikes = nil, -1, 0
	}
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
