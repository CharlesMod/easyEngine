package fit

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/core/gguf"
)

func untiedDenseInfo(tokEmbdMiB int64) gguf.Info {
	const n = 32
	in := gguf.Info{
		Arch:           "qwen3",
		NLayer:         n,
		NKVHead:        4,
		HeadDimK:       128,
		HeadDimV:       128,
		VocabSize:      151936,
		CtxTrain:       131072,
		OutputTied:     false,
		OutputBytes:    600 << 20,
		TokenEmbdBytes: tokEmbdMiB << 20,
	}
	for i := 0; i < n; i++ {
		b := int64(300 << 20) // 32 * 300 = 9600 MiB blocks
		in.Layers = append(in.Layers, LayerOf(4, 128, 128))
		in.BlockBytes = append(in.BlockBytes, b)
		in.DenseBytes += b
	}
	in.DenseBytes += in.OutputBytes + in.TokenEmbdBytes
	return in
}

func LayerOf(heads, dk, dv int) gguf.Layer {
	return gguf.Layer{HasKV: true, KVHeads: heads, HeadDimK: dk, HeadDimV: dv}
}

func TestUntiedTokenEmbdOffloadNearMiss(t *testing.T) {
	// Untied model with 600 MiB token_embd.weight: Seed populates TokenEmbdMiB = 600.
	info := untiedDenseInfo(600)
	fp, _, err := Seed(info, "q8_0")
	if err != nil {
		t.Fatal(err)
	}
	if fp.TokenEmbdMiB != 600 {
		t.Fatalf("TokenEmbdMiB = %.1f, want 600", fp.TokenEmbdMiB)
	}

	// Tied model: OutputTied=true must NEVER set TokenEmbdMiB (offloading LM head kills speed).
	tied := info
	tied.OutputTied = true
	fpTied, _, err := Seed(tied, "q8_0")
	if err != nil {
		t.Fatal(err)
	}
	if fpTied.TokenEmbdMiB != 0 {
		t.Fatalf("tied model must have TokenEmbdMiB=0, got %.1f", fpTied.TokenEmbdMiB)
	}

	// Calculate exact VRAM needed at 1x8192 without offloading token_embd.
	w := Wants{Slots: 1, MinSlots: 1, CtxMax: 8192, CtxFloor: 8192, KVType: "q8_0"}
	fullNeed, _, err := fp.Need(Shape{Slots: 1, CtxPerSlot: 8192, KVType: "q8_0"})
	if err != nil {
		t.Fatal(err)
	}
	// Make room 300 MiB tighter than fullNeed: cannot fit whole on GPU, CAN fit via token_embd=CPU!
	nearMissRoom := Room{VRAMTotal: int(fullNeed) - 300, Margin: -1, RAMAvail: 32768}

	// Untied footprint rescues full-GPU fit with OffloadEmbd=true!
	s, err := Choose(fp, nearMissRoom, w)
	if err != nil {
		t.Fatalf("expected near-miss rescue via OffloadEmbd, got %v", err)
	}
	if !s.OffloadEmbd || s.CPUOnly || s.CPULayers != 0 || s.NCpuMoe != 0 {
		t.Fatalf("expected full-GPU OffloadEmbd shape, got %+v", s)
	}
	args := Args(s)
	idx := slices.Index(args, "-ot")
	if idx < 0 || idx+1 >= len(args) || args[idx+1] != `token_embd\.weight=CPU` {
		t.Fatalf("expected -ot token_embd\\.weight=CPU in Args, got %v", args)
	}
	if !strings.Contains(s.String(), "embd=CPU") {
		t.Fatalf("Shape.String() should note embd=CPU: %q", s.String())
	}

	// Verify Need and HostNeed account for TokenEmbdMiB consistently.
	vNeed, rNeed, err := fp.Need(s)
	if err != nil {
		t.Fatal(err)
	}
	if int(fullNeed-vNeed+0.5) != 600 || rNeed != 600 {
		t.Fatalf("Need(OffloadEmbd): vram=%.1f (full=%.1f) ram=%.1f, want -600/+600", vNeed, fullNeed, rNeed)
	}
	hBase, err := fp.HostNeed(Shape{Slots: 1, CtxPerSlot: 8192, KVType: "q8_0"})
	if err != nil {
		t.Fatal(err)
	}
	hOff, err := fp.HostNeed(s)
	if err != nil {
		t.Fatal(err)
	}
	if hOff-hBase != 600 {
		t.Fatalf("HostNeed delta = %.1f, want 600", hOff-hBase)
	}

	// Tied model in the exact same tight room must refuse (ErrTooBig), never offloading LM head.
	if _, err := Choose(fpTied, nearMissRoom, w); err == nil {
		t.Fatalf("tied model must not offload token_embd")
	}

	// Wants.Whole refuses OffloadEmbd.
	wWhole := w
	wWhole.Whole = true
	if _, err := Choose(fp, nearMissRoom, wWhole); err == nil {
		t.Fatalf("Wants.Whole must not offload token_embd")
	}

	// Unified memory refuses OffloadEmbd (CPU RAM IS GPU VRAM).
	uniRoom := nearMissRoom
	uniRoom.Unified = true
	if _, err := Choose(fp, uniRoom, w); err == nil {
		t.Fatalf("Unified memory must not offload token_embd")
	}

	// Grow pulls token_embd back onto GPU once VRAM frees up!
	roomy := Room{VRAMTotal: int(fullNeed) + 1024, Margin: -1, RAMAvail: 32768}
	grown, ok, err := Grow(fp, s, roomy, w)
	if err != nil || !ok || grown.OffloadEmbd {
		t.Fatalf("Grow should bring token_embd back onto GPU: grown=%+v ok=%v err=%v", grown, ok, err)
	}
}

func TestTokenEmbdStepDownMonotoneAndCalibrate(t *testing.T) {
	info := untiedDenseInfo(600)
	fp, _, err := Seed(info, "q8_0")
	if err != nil {
		t.Fatal(err)
	}
	w := Wants{Slots: 2, MinSlots: 1, CtxMax: 8192, CtxFloor: 4096, KVType: "q8_0"}
	room := Room{VRAMTotal: 16384, Margin: -1, RAMAvail: 32768}

	cur, err := Choose(fp, room, w)
	if err != nil {
		t.Fatal(err)
	}
	prevNeed, _, _ := fp.Need(cur)
	sawOffload := false
	for steps := 0; steps < 64; steps++ {
		next, err := StepDown(fp, cur, room, w)
		if err != nil {
			break
		}
		nNeed, _, err := fp.Need(next)
		if err != nil {
			t.Fatal(err)
		}
		if nNeed >= prevNeed {
			t.Fatalf("StepDown not strictly monotone: %v (%.1f) -> %v (%.1f)", cur, prevNeed, next, nNeed)
		}
		if next.OffloadEmbd {
			sawOffload = true
		}
		cur, prevNeed = next, nNeed
	}
	if !sawOffload {
		t.Fatal("expected StepDown walk to transition through OffloadEmbd=true before dropping slots")
	}

	// Calibrate recovers true un-offloaded FixedMiB from an OffloadEmbd measurement.
	sOff := Shape{Slots: 1, CtxPerSlot: 8192, KVType: "q8_0", OffloadEmbd: true}
	predVRAM, _, _ := fp.Need(sOff)
	book := &Book{}
	c, err := book.Calibrate("k", fp, sOff, int(predVRAM+0.5), time.Now())
	if err != nil || !c.Taken() {
		t.Fatalf("Calibrate on OffloadEmbd shape failed: %+v %v", c, err)
	}
	if diff := c.ImpliedFixedMiB - fp.FixedMiB; diff < -2 || diff > 2 {
		t.Fatalf("ImpliedFixedMiB = %.1f, want ~%.1f", c.ImpliedFixedMiB, fp.FixedMiB)
	}
	// Reading for OffloadEmbd=true does not overwrite Mark for OffloadEmbd=false.
	sOn := Shape{Slots: 1, CtxPerSlot: 8192, KVType: "q8_0", OffloadEmbd: false, VRAMBasis: Predicted}
	if marked := book.Mark("k", sOn); marked.VRAMBasis == Measured {
		t.Fatalf("OffloadEmbd=true reading should not mark OffloadEmbd=false shape as Measured")
	}
}
