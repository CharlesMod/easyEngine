package fit

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Split words: how a shape lays a model out.
const (
	SplitNone      = "none"      // whole on one card
	SplitCards     = "cards"     // across several cards, layer by layer (llama.cpp --split-mode layer)
	SplitProcessor = "processor" // part of it in host memory: layers (CPULayers) or experts (NCpuMoe)
)

// CardShare is one card's part of a shape laid across cards.
type CardShare struct {
	Card    int     `json:"card"`     // the adapter's index, as the caller named it
	Share   float64 `json:"share"`    // the part of the layers it holds, 0 to 1
	VRAMMiB int     `json:"vram_mib"` // predicted card memory it takes
	FreeMiB int     `json:"free_mib"` // the card's budget the share was laid in
}

// CardsShape is a shape on one card or across several.
type CardsShape struct {
	Shape
	Split string      `json:"split"` // SplitNone, SplitCards or SplitProcessor
	Cards []CardShare `json:"cards"`
}

// SplitOf names how s lays its model out on one card: SplitProcessor when any of it is in host
// memory, else SplitNone.
func SplitOf(s Shape) string {
	if s.CPUOnly || s.CPULayers > 0 || s.NCpuMoe > 0 {
		return SplitProcessor
	}
	return SplitNone
}

// CardOverhead is what every card of a layer split holds beyond its share of the weights and the
// cache: the fixed load that is not weights (base and output buffers), the runtime scratch and the
// compute buffer that grows with the context. Each card of the split keeps its own, so a split
// over n cards takes n-1 of them more than the shape on one card. The per-token price is taken
// from the settled footprint (fig.perToken); a footprint settle refuses is NaN, never a price.
func CardOverhead(fp Footprint, ctxTotal int) float64 {
	st, err := settle(&fp, nil, nil, nil)
	if err != nil {
		return math.NaN()
	}
	_, compute := st.fp.perToken(false)
	nonWeights := fp.FixedMiB - fp.WeightsMiB
	if fp.WeightsMiB <= 0 || nonWeights < 0 {
		nonWeights = 512 // a footprint with no weight figure: a conservative fixed part
	}
	return nonWeights + fp.ScratchMiB + compute*float64(ctxTotal)
}

// ChooseCards picks a shape for fp across the cards whose rooms are given, cards[i] naming
// rooms[i]. One room is Choose on it. Several are a layer split: the model is held whole on the
// cards (never in host memory), the layers laid in proportion to each card's budget, and each
// card pays its own overhead (CardOverhead). Every figure is Predicted: no split has been
// measured.
func ChooseCards(fp Footprint, rooms []Room, cards []int, w Wants) (CardsShape, error) {
	if len(rooms) == 0 || len(rooms) != len(cards) {
		return CardsShape{}, fmt.Errorf("fit: %d rooms for %d cards", len(rooms), len(cards))
	}
	if len(rooms) == 1 {
		s, err := Choose(fp, rooms[0], w)
		if err != nil {
			return CardsShape{}, err
		}
		free, _, _ := rooms[0].Budget()
		return CardsShape{Shape: s, Split: SplitOf(s), Cards: []CardShare{{Card: cards[0], Share: 1, VRAMMiB: s.VRAMMiB, FreeMiB: int(free)}}}, nil
	}
	budgets := make([]float64, len(rooms))
	sum := 0.0
	for i, r := range rooms {
		if r.NoGPU || r.Unified {
			return CardsShape{}, fmt.Errorf("fit: card %d cannot hold part of a split", cards[i])
		}
		b, _, err := r.Budget()
		if err != nil {
			return CardsShape{}, err
		}
		budgets[i] = math.Max(b, 0)
		sum += budgets[i]
	}
	wn := w.Norm()
	extra := float64(len(rooms)-1) * CardOverhead(fp, wn.Slots*wn.CtxMax)
	one := Room{VRAMTotal: int(sum - extra), Margin: -1, RAMAvail: rooms[0].RAMAvail, Reserve: rooms[0].Reserve, GPUName: rooms[0].GPUName, SpeedScale: rooms[0].SpeedScale}
	w.Whole = true
	s, err := Choose(fp, one, w)
	if err != nil {
		return CardsShape{}, err
	}
	s.VRAMBasis = Predicted
	ovh := CardOverhead(fp, s.CtxTotal())
	spread := float64(s.VRAMMiB) - ovh // the weights and the cache, laid by share
	cs := CardsShape{Shape: s, Split: SplitCards}
	total := 0
	for i := range rooms {
		share := budgets[i] / sum
		v := int(math.Ceil(spread*share + ovh))
		total += v
		cs.Cards = append(cs.Cards, CardShare{Card: cards[i], Share: math.Round(share*1000) / 1000, VRAMMiB: v, FreeMiB: int(budgets[i])})
	}
	cs.VRAMMiB = total
	return cs, nil
}

// CardsArgs renders the flags that lay a CardsShape on its cards, after the device list is held
// to those cards in order (CUDA_VISIBLE_DEVICES): one card is --split-mode none; several are
// --split-mode layer --tensor-split with each card's share, the first card the main one.
func CardsArgs(cs CardsShape) []string {
	a := Args(cs.Shape)
	if len(cs.Cards) <= 1 {
		return append(a, "--split-mode", "none")
	}
	parts := make([]string, len(cs.Cards))
	for i, c := range cs.Cards {
		parts[i] = strconv.FormatFloat(c.Share, 'f', 3, 64)
	}
	return append(a, "--split-mode", "layer", "--tensor-split", strings.Join(parts, ","), "--main-gpu", "0")
}

// String says the shape and, for a split, each card's part.
func (cs CardsShape) String() string {
	if cs.Split != SplitCards {
		return cs.Shape.String()
	}
	var parts []string
	for _, c := range cs.Cards {
		parts = append(parts, fmt.Sprintf("card %d: %.0f%%, %d MiB", c.Card, c.Share*100, c.VRAMMiB))
	}
	return fmt.Sprintf("%dx%d across %d cards (%s)", cs.Slots, cs.CtxPerSlot, len(cs.Cards), strings.Join(parts, "; "))
}
