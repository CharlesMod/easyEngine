package run

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/plan"
)

// A mind may give its ctx per slot as a range, {"max": N, "floor": F}: the engine lays it at the
// largest ctx in [floor, max], 4096 tokens a step, that the card holds (the fit's free memory less
// the margin), measures what the mind really took (calibrateMind keeps it in the book, which the
// next fit prefers to the estimate), and grows it back toward max when room frees. A plain int is
// the ctx exactly, as ever.

const (
	// mindMarginMiB is the card memory a mind's fit leaves free unless it names its own
	// (margin_mib): the figure of the yield floor. The game profile's fit keeps its own margin.
	mindMarginMiB = 128
	// ctxStep is the step a ranged mind's ctx moves by.
	ctxStep = 4096
	// defaultAutoSlotsMax is the default upper parallelism bound when "slots": "auto".
	defaultAutoSlotsMax = 8
)

// UnmarshalJSON reads ctx_per_slot as an int or {"max", "floor"}, and slots as an int,
// "auto" (1..defaultAutoSlotsMax), or {"floor", "max"}.
func (a *MindAsk) UnmarshalJSON(b []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	floor := 0
	if c := bytes.TrimSpace(raw["ctx_per_slot"]); len(c) > 0 && c[0] == '{' {
		var r struct {
			Max   int `json:"max"`
			Floor int `json:"floor"`
		}
		if err := json.Unmarshal(c, &r); err != nil {
			return fmt.Errorf("ctx_per_slot: %w", err)
		}
		if r.Floor < 256 || r.Max < r.Floor {
			return fmt.Errorf("ctx_per_slot: a range is {\"max\": N, \"floor\": F} with 256 <= floor <= max")
		}
		raw["ctx_per_slot"] = json.RawMessage(strconv.Itoa(r.Max))
		floor = r.Floor
	}
	slotsMax := 0
	if sl := bytes.TrimSpace(raw["slots"]); len(sl) > 0 {
		switch sl[0] {
		case '"':
			var mode string
			if err := json.Unmarshal(sl, &mode); err != nil {
				return fmt.Errorf("slots: %w", err)
			}
			if mode != "auto" {
				return fmt.Errorf("slots: expected int, \"auto\", or {\"floor\": F, \"max\": M}; got %q", mode)
			}
			raw["slots"] = json.RawMessage("1")
			slotsMax = defaultAutoSlotsMax
		case '{':
			var r struct {
				Floor int `json:"floor"`
				Max   int `json:"max"`
			}
			if err := json.Unmarshal(sl, &r); err != nil {
				return fmt.Errorf("slots: %w", err)
			}
			if r.Floor == 0 {
				r.Floor = 1
			}
			if r.Floor < 1 || r.Max < r.Floor {
				return fmt.Errorf("slots: a range is {\"floor\": F, \"max\": M} with 1 <= floor <= max")
			}
			raw["slots"] = json.RawMessage(strconv.Itoa(r.Floor))
			if r.Max > r.Floor {
				slotsMax = r.Max
			}
		}
	}
	if floor > 0 || slotsMax > 0 {
		b, _ = json.Marshal(raw)
	}
	type plain MindAsk // no methods: no recursion
	var p plain
	if err := json.Unmarshal(b, &p); err != nil {
		return err
	}
	*a = MindAsk(p)
	if floor < a.Ctx {
		a.CtxFloor = floor
	}
	a.SlotsMax = slotsMax
	a.settle()
	return nil
}

// ranged reports whether the ask gives a range of ctx.
func (a MindAsk) ranged() bool { return a.CtxFloor > 0 && a.CtxFloor < a.Ctx }

// autoSlots reports whether the ask allows auto-scaling parallelism above its floor slots.
func (a MindAsk) autoSlots() bool {
	base := max(1, a.Slots)
	return a.SlotsMax > base
}

// autoFill reports whether the mind auto-sizes ctx_per_slot, slots, or both.
func (a MindAsk) autoFill() bool { return a.ranged() || a.autoSlots() }

// settle fills what a mind's fit is asked beside its shape: the margin a mind keeps (128 MiB
// unless margin_mib), and what its speculation adds to the footprint. It is idempotent.
func (a *MindAsk) settle() {
	if a.MarginMiB == 0 {
		a.MarginMiB = mindMarginMiB
	}
	a.mtp = false
	a.draftTypes = nil
	for _, t := range a.Spec {
		t = strings.TrimSpace(t)
		if t == "draft-mtp" {
			a.mtp = true
		}
		if strings.HasPrefix(strings.ToLower(t), "draft-") {
			a.draftTypes = append(a.draftTypes, t)
		}
	}
	a.draftPath = strings.TrimSpace(a.Draft)
	a.ub, a.nCpuMoe, a.moeCacheMiB, a.noMoeCache, a.draftK, a.draftV = 512, 0, 0, false, "f16", "f16"
	a.draftNMax, a.draftNGL, a.draftUB = 0, -1, 0
	if a.MoECacheMiB < 0 {
		a.noMoeCache = true
	} else if a.MoECacheMiB > 0 {
		a.moeCacheMiB = a.MoECacheMiB
	}
	for i := 0; i+1 < len(a.Args); i++ {
		switch a.Args[i] {
		case "-ub", "--ubatch-size":
			if n, err := strconv.Atoi(a.Args[i+1]); err == nil && n > 0 {
				a.ub = n
			}
		case "-ncmoe", "--n-cpu-moe":
			if n, err := strconv.Atoi(a.Args[i+1]); err == nil && n > 0 {
				a.nCpuMoe = n
			}
		case "--moe-cache-mib":
			if n, err := strconv.Atoi(a.Args[i+1]); err == nil && n > 0 {
				a.moeCacheMiB = n
			}
		case "-ctkd", "--cache-type-k-draft", "--spec-draft-type-k":
			a.draftK = a.Args[i+1]
		case "-ctvd", "--cache-type-v-draft", "--spec-draft-type-v":
			a.draftV = a.Args[i+1]
		case "-md", "--model-draft", "--spec-draft-model":
			if a.draftPath == "" {
				a.draftPath = strings.TrimSpace(a.Args[i+1])
			}
		case "--spec-draft-n-max", "--draft-max", "--draft-n", "--draft":
			if n, err := strconv.Atoi(a.Args[i+1]); err == nil && n > 0 {
				a.draftNMax = n
			}
		case "--spec-draft-n-ubatch":
			if n, err := strconv.Atoi(a.Args[i+1]); err == nil && n > 0 {
				a.draftUB = n
			}
		case "-ngld", "--spec-draft-ngl", "--gpu-layers-draft", "--n-gpu-layers-draft":
			a.draftNGL = parseDraftNGL(a.Args[i+1])
		}
	}
	a.mtp = a.mtp && a.draftPath == ""
}

// moeOffloadSeed adjusts the footprint when a mind explicitly passes --n-cpu-moe N (and optional
// --moe-cache-mib M) in its Args, so unmeasured first-boot sizing matches what llama-server allocates.
func moeOffloadSeed(fp fit.Footprint, a FitAsk) fit.Footprint {
	if a.nCpuMoe <= 0 || !fp.MoE || fp.ExpertLayers <= 0 || fp.ExpertMiBPerLayer <= 0 {
		return fp
	}
	moved := min(a.nCpuMoe, fp.ExpertLayers)
	saved := float64(moved) * fp.ExpertMiBPerLayer
	sched := fp.MoESchedMiB
	if sched <= 0 {
		sched = 180
	}
	fp.FixedMiB = max(0, fp.FixedMiB-saved+sched+float64(max(0, a.moeCacheMiB)))
	if fp.WeightsMiB > 0 {
		fp.WeightsMiB = max(0, fp.WeightsMiB-saved)
	}
	return fp
}

// mtpSeed adds to a footprint what a model with its own MTP head (draft-mtp, no drafter file)
// holds on the card beyond a plain run: the draft context's cache, one full-attention layer's, at
// the draft's cache types (-ctkd, -ctvd), and its compute buffers, taken as two buffers of the
// logits' size (-ub x vocabulary x 4 bytes), where the head is read out. Fitted on one reading
// (Qwen3.8-27B Q3_K_XL, -ub 512, q4_0: the estimate was 593 to 611 MiB under what the card
// took; this adds 573); a later reading of the file in the book replaces the fixed part.
func (s *Supervisor) mtpSeed(fp fit.Footprint, path string, a FitAsk) fit.Footprint {
	if !a.mtp || path == "" || !hasMTP(path) {
		return fp
	}
	info, err := plan.ReadInfo(path)
	if err != nil {
		return fp
	}
	layers := 0
	for _, l := range info.Layers {
		if l.HasKV && !l.SWA {
			layers++
		}
	}
	if layers > 0 && fp.PerTokenMiB > 0 {
		bk, e1 := fit.KVBytes(a.draftK)
		bv, e2 := fit.KVBytes(a.draftV)
		bt, e3 := fit.KVBytes(fp.KVType)
		if e1 == nil && e2 == nil && e3 == nil && bt > 0 {
			fp.PerTokenMiB += fp.PerTokenMiB / float64(layers) * (bk + bv) / (2 * bt)
		}
	}
	ub := a.ub
	if ub <= 0 {
		ub = 512
	}
	fp.FixedMiB += 2 * float64(ub) * float64(info.VocabSize) * 4 / (1 << 20)
	return fp
}

// pickCtx is the largest ctx in [floor, max] (4096 a step from the floor, the max itself when it
// is reached) the card holds, within the ceiling a failed laying set; credit is card memory the
// mind holds now that its re-forming frees. Where not even the floor fits it answers the floor.
func (s *Supervisor) pickCtx(ctx context.Context, a MindAsk, credit int) (int, FitAnswer, error) {
	hi := a.Ctx
	s.minds.mu.Lock()
	if c := s.minds.ceil[a.Name]; c > 0 && c < hi {
		hi = max(c, a.CtxFloor)
	}
	s.minds.mu.Unlock()
	q := a.FitAsk
	q.Ctx, q.CtxFloor, q.CreditMiB = hi, a.CtxFloor, credit
	if hi <= a.CtxFloor {
		q.CtxFloor = 0
	}
	ans, err := s.Fit(ctx, q)
	if err != nil {
		return 0, ans, err
	}
	cf := fitOf(ans)
	if cf == nil || cf.Fits != "yes" || cf.Shape == nil {
		return a.CtxFloor, ans, nil // the laying says why it does not fit
	}
	c := cf.Shape.CtxPerSlot
	if c >= hi {
		s.logPick(a, c, hi, cf)
		return c, ans, nil
	}
	stepped := a.CtxFloor + (c-a.CtxFloor)/ctxStep*ctxStep
	if stepped == c || stepped < a.CtxFloor {
		s.logPick(a, c, hi, cf)
		return c, ans, nil
	}
	q.Ctx, q.CtxFloor = stepped, 0
	ans2, err := s.Fit(ctx, q)
	if err != nil {
		return 0, ans, err
	}
	if cf2 := fitOf(ans2); cf2 != nil && cf2.Fits == "yes" {
		s.logPick(a, stepped, hi, cf2)
		return stepped, ans2, nil
	}
	s.logPick(a, c, hi, cf)
	return c, ans, nil
}

// logPick says in the engine's log what a ranged mind was laid at and why: the ctx, what the fit
// says it takes, the room it was held to, and where each figure came from.
func (s *Supervisor) logPick(a MindAsk, ctx, hi int, cf *CardFit) {
	need := 0
	if cf.Shape != nil {
		need = cf.Shape.VRAMMiB
	}
	s.logf("mind %s: ctx %d picked in [%d, %d]: needs %d MiB (%s) of %d MiB free after the margin; %s",
		a.Name, ctx, a.CtxFloor, hi, need, cf.Basis, cf.FreeMiB, cf.Source)
}

// pickShape fills the card(s) in two stages:
//  1. Maximize ctx_per_slot in [floor, max] at the base slot count (default 1).
//  2. If ctx_per_slot reached its ceiling and autoSlots() is enabled, turn up parallelism
//     (slots up to SlotsMax, clamped by any OOM slot ceiling) while VRAM remains.
func (s *Supervisor) pickShape(ctx context.Context, a MindAsk, credit int) (int, int, FitAnswer, error) {
	baseSlots := max(1, a.Slots)
	base := a
	base.Slots = baseSlots
	var bestCtx int
	var ans FitAnswer
	var err error
	if base.ranged() {
		bestCtx, ans, err = s.pickCtx(ctx, base, credit)
	} else {
		q := base.FitAsk
		q.Slots, q.CreditMiB = baseSlots, credit
		ans, err = s.Fit(ctx, q)
		bestCtx = base.Ctx
		if cf := fitOf(ans); cf != nil && cf.Fits == "yes" && cf.Shape != nil && cf.Shape.CtxPerSlot > 0 {
			bestCtx = cf.Shape.CtxPerSlot
		}
	}
	if err != nil {
		return baseSlots, 0, ans, err
	}
	cf := fitOf(ans)
	if cf == nil || cf.Fits != "yes" || !a.autoSlots() {
		return baseSlots, bestCtx, ans, nil
	}
	// Only turn up parallelism once the single (or floor) slot reached its max ctx.
	hi := a.Ctx
	s.minds.mu.Lock()
	if c := s.minds.ceil[a.Name]; c > 0 && c < hi {
		hi = max(c, a.CtxFloor)
	}
	slotMax := a.SlotsMax
	if sc := s.minds.slotCeil[a.Name]; sc > 0 && sc < slotMax {
		slotMax = max(sc, baseSlots)
	}
	s.minds.mu.Unlock()
	if bestCtx < hi || slotMax <= baseSlots {
		return baseSlots, bestCtx, ans, nil
	}
	bestSlots := baseSlots
	bestAns := ans
	var baseShape *fit.Shape
	if cf.Shape != nil {
		sh := cf.Shape.Shape
		baseShape = &sh
	}
	for n := baseSlots + 1; n <= slotMax; n++ {
		q := a.FitAsk
		q.Slots, q.Ctx, q.CtxFloor, q.CreditMiB = n, bestCtx, 0, credit
		cand, ferr := s.Fit(ctx, q)
		if ferr != nil {
			break
		}
		ccf := fitOf(cand)
		if ccf == nil || ccf.Fits != "yes" {
			break
		}
		if baseShape != nil && ccf.Shape != nil && autoSlotsDegradesMoE(*baseShape, ccf.Shape.Shape) {
			break
		}
		bestSlots = n
		bestAns = cand
	}
	if bestSlots > baseSlots {
		if bcf := fitOf(bestAns); bcf != nil && bcf.Shape != nil {
			s.logf("mind %s: auto-fill picked %d x %d (slots [%d, %d]): needs %d MiB (%s) of %d MiB free; %s",
				a.Name, bestSlots, bestCtx, baseSlots, slotMax, bcf.Shape.VRAMMiB, bcf.Basis, bcf.FreeMiB, bcf.Source)
		}
	}
	return bestSlots, bestCtx, bestAns, nil
}

// autoSlotsDegradesMoE reports whether scaling slots from base to cand would
// cannibalize GPU-resident expert layers or the GPU MoE expert cache to buy
// idle extra KV slots.
func autoSlotsDegradesMoE(base, cand fit.Shape) bool {
	if cand.CPUOnly && !base.CPUOnly {
		return true
	}
	if cand.CPULayers > base.CPULayers {
		return true
	}
	if cand.NCpuMoe > base.NCpuMoe {
		return true
	}
	if base.MoeCacheMiB > 0 && cand.NCpuMoe > 0 {
		if cand.MoeCacheMiB < base.MoeCacheMiB || cand.MoeCacheCPUShare > base.MoeCacheCPUShare {
			return true
		}
	}
	return false
}

// StartMind is POST /engine/v1/minds. For an auto-fill mind whose laying ran out of memory
// (the server ended loading with an out-of-memory line):
//   - when auto-slots scaled above its floor, step slotCeil down until it fits or reaches baseSlots;
//   - otherwise, for a ctx range, step ctx down once and retry; never try again after that.
func (s *Supervisor) StartMind(ctx context.Context, a MindAsk) (Mind, error) {
	m, err := s.startMind(ctx, a)
	for err == nil && m.Phase == "ended" {
		s.minds.mu.Lock()
		mr := s.minds.m[m.Name]
		ask := s.minds.asks[m.Name]
		oom := mr != nil && mr.oom
		s.minds.mu.Unlock()
		if !oom || !ask.autoFill() {
			return m, nil
		}
		baseSlots := max(1, ask.Slots)
		if ask.autoSlots() && m.Shape.Slots > baseSlots {
			s.capSlots(m.Name, m.Shape.Slots-1)
			s.logf("mind %s: ran out of memory at %d x %d; trying %d slots", m.Name, m.Shape.Slots, m.Shape.CtxPerSlot, m.Shape.Slots-1)
			m, err = s.startMind(ctx, ask)
			continue
		}
		if !ask.ranged() || m.Shape.CtxPerSlot-ctxStep < ask.CtxFloor {
			return m, nil
		}
		s.capCtx(m.Name, m.Shape.CtxPerSlot-ctxStep)
		s.logf("mind %s: ran out of memory at %d per slot; laid once more at the next step down", m.Name, m.Shape.CtxPerSlot)
		m, err = s.startMind(ctx, ask)
		break
	}
	if err == nil && m.Phase == "ready" {
		s.pokeMindYield()
	}
	return m, err
}

// capCtx keeps a ceiling on a ranged mind's ctx: the largest the card was seen to hold.
func (s *Supervisor) capCtx(name string, ceil int) {
	s.minds.mu.Lock()
	if s.minds.ceil == nil {
		s.minds.ceil = map[string]int{}
	}
	s.minds.ceil[name] = ceil
	s.minds.mu.Unlock()
}

// capSlots keeps a ceiling on an auto-slots mind's parallelism after an OOM.
func (s *Supervisor) capSlots(name string, ceil int) {
	s.minds.mu.Lock()
	if s.minds.slotCeil == nil {
		s.minds.slotCeil = map[string]int{}
	}
	s.minds.slotCeil[name] = ceil
	s.minds.mu.Unlock()
}

// roomEvent is room freed (another mind slept or stopped, a game or another process ended): the
// ceilings a failure set are lifted, and the auto-fill minds are looked at to grow. freed false is
// the mind idle: the ceilings stay.
func (s *Supervisor) roomEvent(freed bool) {
	s.minds.mu.Lock()
	if freed {
		s.minds.ceil = nil
		s.minds.slotCeil = nil
		s.minds.roomSeq++
	}
	if s.minds.noGrow || s.minds.away {
		s.minds.mu.Unlock()
		return
	}
	if s.minds.growing {
		s.minds.growAgain = true
		s.minds.mu.Unlock()
		return
	}
	s.minds.growing = true
	s.minds.mu.Unlock()
	go func() {
		for {
			s.growMinds()
			s.minds.mu.Lock()
			if !s.minds.growAgain || s.minds.noGrow || s.minds.away {
				s.minds.growing, s.minds.growAgain = false, false
				s.minds.mu.Unlock()
				return
			}
			s.minds.growAgain = false
			s.minds.mu.Unlock()
		}
	}()
}

// growMinds looks at each idle ready mind of a range below its max, once for each state of the
// room: where a larger ctx fits (the mind's own memory counted free), it is re-formed to it. The
// re-forming holds calls at the door; it is done only while no call is in the air.
func (s *Supervisor) growMinds() {
	s.minds.mu.Lock()
	if s.minds.turn.swapping != nil || len(s.minds.turn.waiters) > 0 {
		s.minds.mu.Unlock()
		return
	}
	var names []string
	for n, m := range s.minds.m {
		hi := m.ask.Ctx
		if c := s.minds.ceil[n]; c > 0 && c < hi {
			hi = c
		}
		slotHi := m.ask.SlotsMax
		if sc := s.minds.slotCeil[n]; sc > 0 && sc < slotHi {
			slotHi = sc
		}
		canGrowCtx := m.ask.ranged() && m.Shape.CtxPerSlot+ctxStep <= hi
		canGrowSlots := m.ask.autoSlots() && m.Shape.Slots < slotHi
		if m.Phase == "ready" && (canGrowCtx || canGrowSlots) && len(m.Cards) == 1 &&
			m.InFlight == 0 && m.holding == 0 && len(m.queue) == 0 && !m.autoing && s.minds.shaping[n] == nil &&
			!m.triedOnce(s.minds.roomSeq) {
			names = append(names, n)
		}
	}
	s.minds.mu.Unlock()
	for _, n := range names {
		s.growMind(n)
	}
}

// triedOnce says whether a growth was looked at for this state of the room, and marks it so.
func (m *mindRun) triedOnce(seq uint64) bool {
	if m.tried == seq+1 {
		return true
	}
	return false
}

func (s *Supervisor) growMind(name string) {
	s.minds.mu.Lock()
	m := s.minds.m[name]
	if m == nil || m.Phase != "ready" || m.InFlight > 0 || s.minds.shaping[name] != nil ||
		s.minds.turn.swapping != nil || len(s.minds.turn.waiters) > 0 {
		s.minds.mu.Unlock()
		return
	}
	ask, curSlots, curCtx, pid, seq := m.ask, m.Shape.Slots, m.Shape.CtxPerSlot, m.Pid, s.minds.roomSeq
	m.tried = seq + 1
	s.minds.mu.Unlock()
	held, _ := s.cfg.Measure(context.Background(), pid)
	targetSlots, targetCtx, _, err := s.pickShape(context.Background(), ask, held)
	if err != nil {
		return
	}
	if targetSlots <= curSlots && targetCtx < curCtx+ctxStep {
		return
	}
	why := fmt.Sprintf("room freed: %d x %d -> %d x %d", curSlots, curCtx, targetSlots, targetCtx)
	s.logf("mind %s: the engine grows it: %s", name, why)
	r, err := s.reformMind(name, ShapeAsk{Slots: targetSlots, CtxPerSlot: targetCtx}, why, true)
	if err == nil && r.PutBack {
		if targetSlots > curSlots {
			s.capSlots(name, targetSlots-1)
		} else {
			s.capCtx(name, targetCtx-ctxStep)
		}
	}
}

// marginOf is the margin a room leaves free: its own, or the default of the card.
func marginOf(r fit.Room) int {
	if r.Margin < 0 {
		return 0
	}
	if r.Margin == 0 {
		return fit.DefaultMargin(r.VRAMTotal)
	}
	return r.Margin
}

// slopeFromReadings is the footprint with the per-token cost the book's readings show, where two
// readings of this shape (same slots and cache type, on the card whole) at ctx 8192 or more apart
// say it is steeper than the seed's: the estimate's slope is the seed's, and a fixed part read at
// one ctx carries it to a larger one a few MiB per thousand tokens short, which at the edge of the
// card is an out-of-memory. The slope is only ever raised, and the fixed part is anchored so the
// larger reading is exactly met.
func slopeFromReadings(fp fit.Footprint, rs []fit.Reading, w fit.Wants) (fit.Footprint, bool) {
	var lo, hi *fit.Reading
	for i := range rs {
		r := &rs[i]
		if r.CPUOnly || r.NCpuMoe != 0 || r.CPULayers != 0 || r.Slots != w.Slots || r.KVType != w.KVType || r.VRAMMiB <= 0 {
			continue
		}
		if lo == nil || r.CtxPerSlot < lo.CtxPerSlot {
			lo = r
		}
		if hi == nil || r.CtxPerSlot > hi.CtxPerSlot {
			hi = r
		}
	}
	if lo == nil || hi == nil || hi.CtxPerSlot-lo.CtxPerSlot < 8192 {
		return fp, false
	}
	slope := float64(hi.VRAMMiB-lo.VRAMMiB) / float64((hi.CtxPerSlot-lo.CtxPerSlot)*w.Slots)
	cur := fp.PerTokenMiB + fp.ComputePerTokenMiB
	if slope <= cur {
		return fp, false
	}
	adj := fp
	adj.PerTokenMiB += slope - cur
	at := fit.Shape{Slots: hi.Slots, CtxPerSlot: hi.CtxPerSlot, KVType: hi.KVType}
	need, _, err := adj.Need(at)
	if err != nil {
		return fp, false
	}
	adj.FixedMiB += float64(hi.VRAMMiB) - need
	return adj, true
}
