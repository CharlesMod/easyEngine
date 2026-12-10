package run

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/plan"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
)

// More than one card (docs/ENGINE.md section 7m). The engine's own mind keeps its one card,
// chosen as before; these read every card and judge a model on any of them, alone or across
// several, without changing that choice.

// CardInfo is one card, as GET /engine/v1/cards says it.
type CardInfo struct {
	Index    int    `json:"index"`
	Name     string `json:"name"`
	UUID     string `json:"uuid,omitempty"`
	PCI      string `json:"pci,omitempty"`
	TotalMiB int    `json:"total_mib"`
	UsedMiB  int    `json:"used_mib"` // -1 unknown
	// FreeMiB is what a model may take on it now: the total less others, the host's share and
	// the margin (the reserve below), as the plan counts it.
	FreeMiB   int                `json:"free_mib"`
	Reserve   gpusense.Reserve   `json:"reserve"`
	Engine    bool               `json:"engine"`          // the engine's own mind runs here (or would)
	Minds     []string           `json:"minds,omitempty"` // the minds (POST /engine/v1/minds) laid on it
	Processes []gpusense.Process `json:"processes"`
}

// CardsInfo is GET /engine/v1/cards.
type CardsInfo struct {
	Cards  []CardInfo `json:"cards"`
	Engine int        `json:"engine_card"` // the engine's own mind's card; -1 none
}

// cardsNow senses the cards once: the picture, the hardware and each discrete card's reserve.
func (s *Supervisor) cardsNow(ctx context.Context) (gpusense.Picture, map[int]gpusense.GPUSummary, []int, error) {
	hw, err := s.Hardware(ctx, false)
	if err != nil {
		return gpusense.Picture{}, nil, nil, err
	}
	host, est := s.hostInfo()
	pic := s.cfg.Sense(ctx, s.ours.pids(), host.PID)
	idx := plan.Discrete(pic, hw)
	sums := map[int]gpusense.GPUSummary{}
	for _, i := range idx {
		if sum, ok := plan.MeasureReserveCard(pic, hw, host, est, i); ok {
			sums[i] = sum
		}
	}
	return pic, sums, idx, nil
}

// Cards is GET /engine/v1/cards.
func (s *Supervisor) Cards(ctx context.Context) (CardsInfo, error) {
	pic, sums, idx, err := s.cardsNow(ctx)
	if err != nil {
		return CardsInfo{}, err
	}
	s.mu.Lock()
	engine := -1
	if s.gpu.sum != nil {
		engine = s.gpu.sum.EngineAdapter
	}
	s.mu.Unlock()
	on := s.minds.byCard()
	out := CardsInfo{Cards: []CardInfo{}, Engine: engine}
	for _, i := range idx {
		sum, ok := sums[i]
		if !ok {
			continue
		}
		a, _ := adapterOf(sum.Adapters, i)
		procs := pic.OnAdapter(i)
		if procs == nil {
			procs = []gpusense.Process{}
		}
		out.Cards = append(out.Cards, CardInfo{Index: i, Name: a.Name, UUID: a.UUID, PCI: a.PCI,
			TotalMiB: sum.Reserve.TotalMiB, UsedMiB: a.UsedMiB, FreeMiB: sum.FreeForModelMiB, Reserve: sum.Reserve,
			Engine: i == engine, Minds: on[i], Processes: procs})
	}
	return out, nil
}

func adapterOf(as []gpusense.Adapter, i int) (gpusense.Adapter, bool) {
	for _, a := range as {
		if a.Index == i {
			return a, true
		}
	}
	return gpusense.Adapter{}, false
}

// FitAsk is POST /engine/v1/fit: a model (a catalogue id, or a GGUF file's path on this
// machine), the context per slot, the slots, the cache type, and the cards to judge it on (none:
// each card alone, and across them all where there are several).
type FitAsk struct {
	Model  string `json:"model,omitempty"`
	Path   string `json:"path,omitempty"`
	Ctx    int    `json:"ctx_per_slot"`
	Slots  int    `json:"slots,omitempty"`
	KVType string `json:"kv_type,omitempty"`
	Cards  []int  `json:"cards,omitempty"`
	// MarginMiB is the card memory held back beside the shape, in place of the engine's own
	// margin (max(512, 4% of the card)), for a caller that has measured its shape and packs a card
	// tighter. 0 keeps the engine's.
	MarginMiB int `json:"margin_mib,omitempty"`

	// CtxFloor, with Ctx the most, asks the fit for the largest ctx per slot in [CtxFloor, Ctx]
	// that fits (a mind's ctx_per_slot range, run/mindfill.go); 0 asks Ctx exactly.
	CtxFloor int `json:"-"`
	// CreditMiB is card memory held by a process of ours that the shape replaces (a mind being
	// re-formed): it is not counted as another's.
	CreditMiB int `json:"-"`
	// what a mind adds to the footprint (run/mindfill.go): its MTP head's draft context, the draft's
	// cache types, the -ub it is laid with, and any explicit --n-cpu-moe offload count
	mtp            bool
	ub             int
	nCpuMoe        int
	draftK, draftV string
}

// CardFit is the verdict on one set of cards: one card, or several split by layer.
type CardFit struct {
	Cards []int  `json:"cards"`
	Fits  string `json:"fits"` // yes | no
	Why   string `json:"why"`
	// Limit is what stops a "no" (the plan's codes: vram, model, kv_type).
	Limit string `json:"limit,omitempty"`
	// Shape is the shape it takes, with each card's share; Split says how it is laid out:
	// "none" whole on one card, "cards" across cards, "processor" partly in host memory.
	Shape *fit.CardsShape `json:"shape,omitempty"`
	// Basis is "measured" where a mind of this file was laid on a card of this kind and its card
	// memory read (single cards only), else "predicted".
	Basis fit.Basis `json:"basis,omitempty"`
	// Source says where each figure of the verdict came from: the footprint's fixed part and its
	// per-token slope (book reading or seed), and the card's total, others, host reserve and margin.
	Source  string `json:"source,omitempty"`
	NeedMiB int    `json:"need_mib,omitempty"` // with a "no": the card memory it would take
	FreeMiB int    `json:"free_mib"`           // the card memory free for it on these cards
}

// FitAnswer is the answer to a FitAsk.
type FitAnswer struct {
	Model     string    `json:"model,omitempty"`
	Path      string    `json:"path"`
	Ctx       int       `json:"ctx_per_slot"`
	Slots     int       `json:"slots"`
	KVType    string    `json:"kv_type"`
	Estimated bool      `json:"estimated"` // the figures rest on a guess, not the file's header
	Basis     fit.Basis `json:"basis"`
	Alone     []CardFit `json:"alone"`
	Across    *CardFit  `json:"across,omitempty"`
}

// ErrNoFitModel is a FitAsk that names no model the engine can read.
var ErrNoFitModel = errors.New("no such model")

// footprintFor reads the footprint of the model an ask names: its header where the file is on
// this machine, else (a catalogue model not installed) its catalogue figures.
func (s *Supervisor) footprintFor(model, path, kv string) (fit.Footprint, string, string, error) {
	if path != "" {
		if !filepath.IsAbs(path) {
			return fit.Footprint{}, "", "", fmt.Errorf("%w: a path must be absolute", ErrNoFitModel)
		}
		info, err := plan.ReadInfo(path)
		if err != nil {
			return fit.Footprint{}, "", "", fmt.Errorf("%w: %v", ErrNoFitModel, err)
		}
		fp, err := plan.Seed(info, kv)
		return fp, "", path, err
	}
	cat, err := s.catalog()
	if err != nil {
		return fit.Footprint{}, "", "", err
	}
	m, ok := cat.Model(model)
	if !ok {
		return fit.Footprint{}, "", "", fmt.Errorf("%w: %q is not in the catalogue", ErrNoFitModel, model)
	}
	if s.modelInstalled(m) {
		if info, err := plan.ReadInfo(s.modelPath(m)); err == nil {
			fp, err := plan.Seed(info, kv)
			return fp, m.ID, s.modelPath(m), err
		}
	}
	fp, err := plan.SeedFromSize(m, kv)
	return fp, m.ID, "", err
}

func fitWants(a FitAsk) fit.Wants {
	floor := a.Ctx
	if a.CtxFloor > 0 && a.CtxFloor < a.Ctx {
		floor = a.CtxFloor
	}
	return fit.Wants{Slots: a.Slots, MinSlots: a.Slots, CtxMax: a.Ctx, CtxFloor: floor, KVType: a.KVType, Whole: true, MinTPS: -1}
}

// Fit is POST /engine/v1/fit.
func (s *Supervisor) Fit(ctx context.Context, a FitAsk) (FitAnswer, error) {
	if a.Slots <= 0 {
		a.Slots = 1
	}
	if a.Ctx <= 0 {
		a.Ctx = 8192
	}
	if a.KVType == "" {
		s.mu.Lock()
		a.KVType = s.st.KVType
		s.mu.Unlock()
		if a.KVType == "" {
			a.KVType = "q4_0"
		}
	}
	fp, id, path, err := s.footprintFor(a.Model, a.Path, a.KVType)
	if err != nil {
		return FitAnswer{}, err
	}
	fp = s.mtpSeed(fp, path, a)
	fp = moeOffloadSeed(fp, a)
	_, sums, idx, err := s.cardsNow(ctx)
	if err != nil {
		return FitAnswer{}, err
	}
	hw, _ := s.Hardware(ctx, false)
	room := func(i int) (fit.Room, bool) {
		sum, ok := sums[i]
		if !ok {
			return fit.Room{}, false
		}
		r := plan.RoomForRun(hw, sum, s.backendNow())
		if a.MarginMiB > 0 {
			r.Margin = a.MarginMiB
		}
		if a.CreditMiB > 0 {
			r.Others = max(0, r.Others-a.CreditMiB)
		}
		return r, true
	}
	ans := FitAnswer{Model: id, Path: path, Ctx: a.Ctx, Slots: a.Slots, KVType: a.KVType, Estimated: fp.Estimated, Basis: fit.Predicted, Alone: []CardFit{}}
	sets := [][]int{}
	if len(a.Cards) > 0 {
		sets = append(sets, a.Cards)
	} else {
		for _, i := range idx {
			sets = append(sets, []int{i})
		}
		if len(idx) > 1 {
			sets = append(sets, idx)
		}
	}
	for _, set := range sets {
		cf := s.fitOn(fp, fitWants(a), set, room, path, a.nCpuMoe)
		if len(set) == 1 {
			ans.Alone = append(ans.Alone, cf)
		} else {
			c := cf
			ans.Across = &c
		}
	}
	return ans, nil
}

// fitOn judges fp under w on the cards of set.
func (s *Supervisor) fitOn(fp fit.Footprint, w fit.Wants, set []int, room func(int) (fit.Room, bool), path string, explicitNCpuMoe int) CardFit {
	cf := CardFit{Cards: append([]int(nil), set...)}
	var rooms []fit.Room
	for _, i := range set {
		r, ok := room(i)
		if !ok {
			cf.Fits, cf.Why, cf.Limit = "no", fmt.Sprintf("no card %d with memory of its own", i), "vram"
			return cf
		}
		if b, _, err := r.Budget(); err == nil {
			cf.FreeMiB += int(b)
		}
		rooms = append(rooms, r)
	}
	key := ""
	if len(set) == 1 && path != "" {
		// what a mind of this file measured on a card of this name (run/minds.go) is laid on the seed
		key = s.mindKey(path, rooms[0].GPUName)
		s.mu.Lock()
		fp = s.st.Book.Footprint(key, fp)
		entry := s.st.Book.Entries[key]
		s.mu.Unlock()
		cf.Source = "fixed " + string(fp.Basis)
		if adj, ok := slopeFromReadings(fp, entry.Readings, w); ok {
			fp = adj
			cf.Source += ", slope measured"
		} else {
			cf.Source += ", slope seed"
		}
	}
	cf.Source = strings.TrimPrefix(cf.Source+fmt.Sprintf("; card %d MiB, others %d, host reserve %d, margin %d", rooms[0].VRAMTotal, rooms[0].Others, rooms[0].GameReserve, marginOf(rooms[0])), "; ")
	cs, err := fit.ChooseCards(fp, rooms, set, w)
	if err != nil && errors.Is(err, fit.ErrTooBig) && len(set) == 1 && fp.MoE && w.Whole && explicitNCpuMoe == 0 {
		// Single-card MoE that does not fit whole: let fit.Choose offload only the minimum
		// expert layers via --n-cpu-moe while keeping all dense/attention layers and KV on GPU.
		wMoe := w
		wMoe.Whole = false
		if cand, cerr := fit.ChooseCards(fp, rooms, set, wMoe); cerr == nil && !cand.CPUOnly && cand.CPULayers == 0 {
			cs, err = cand, nil
		}
	}
	if err == nil && key != "" {
		s.mu.Lock()
		cs.Shape = s.st.Book.Mark(key, cs.Shape)
		s.mu.Unlock()
		cs.Cards[0].VRAMMiB = cs.VRAMMiB
	}
	if err == nil {
		cf.Basis = cs.VRAMBasis
		cf.Fits, cf.Shape = "yes", &cs
		cf.Why = "fits: " + cs.String()
		return cf
	}
	cf.Fits = "no"
	var kt *fit.KVTypeError
	switch {
	case errors.As(err, &kt):
		cf.Why, cf.Limit = err.Error(), "kv_type"
		return cf
	case !errors.Is(err, fit.ErrTooBig):
		cf.Why, cf.Limit = err.Error(), "model"
		return cf
	}
	need, _, nerr := fp.Need(fit.Shape{Slots: w.Slots, CtxPerSlot: w.CtxFloor, KVType: w.KVType})
	if nerr == nil {
		cf.NeedMiB = int(need) + int(float64(len(set)-1)*fit.CardOverhead(fp, w.Slots*w.CtxFloor))
	}
	where := fmt.Sprintf("card %d has", set[0])
	if len(set) > 1 {
		where = fmt.Sprintf("%d cards have", len(set))
	}
	cf.Why, cf.Limit = fmt.Sprintf("needs %d MiB at %d x %d; %s %d free", cf.NeedMiB, w.Slots, w.CtxFloor, where, cf.FreeMiB), "vram"
	return cf
}
