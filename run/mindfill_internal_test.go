package run

import (
	"os"
	"testing"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/plan"
)

const bonfireGGUF = "/home/cmod/.hive/models/Qwen3.8-27B-ASCII-Condensed-Heretic-Q3_K_XL.gguf"

func TestMindAskSettle(t *testing.T) {
	a := MindAsk{Spec: []string{"draft-mtp", "ngram-mod"}, Args: []string{"--spec-draft-n-max", "1", "-ctkd", "q4_0", "-ctvd", "q4_0", "-ub", "256"}}
	a.settle()
	if !a.mtp || a.ub != 256 || a.draftK != "q4_0" || a.draftV != "q4_0" || a.MarginMiB != mindMarginMiB {
		t.Fatalf("settle: %+v", a.FitAsk)
	}
	b := MindAsk{Spec: []string{"draft-mtp"}, Draft: "/d.gguf", FitAsk: FitAsk{MarginMiB: 600}}
	b.settle()
	if b.mtp || b.ub != 512 || b.draftK != "f16" || b.MarginMiB != 600 {
		t.Fatalf("a drafter file has no head term, a margin asked stays, ub is 512 and the draft's cache f16 unless said: %+v", b.FitAsk)
	}
}

// The bonfire case: the estimate for the dense 27B Q3_K_XL (1 x 65536, q4_0, draft-mtp, -ub 512,
// -ctkd/-ctvd q4_0) was 13807 MiB; the card took 14400 at ready and 14414 after a call (RTX 5080,
// b12651-easy1). With the MTP head's draft context in the seed it lands within 100 MiB.
func TestMTPSeedPinsBonfire(t *testing.T) {
	if _, err := os.Stat(bonfireGGUF); err != nil {
		t.Skip("the bonfire file is not on this machine")
	}
	info, err := plan.ReadInfo(bonfireGGUF)
	if err != nil {
		t.Fatal(err)
	}
	seed, _, err := fit.Seed(info, "q4_0")
	if err != nil {
		t.Fatal(err)
	}
	a := MindAsk{Spec: []string{"draft-mtp", "ngram-mod"}, Args: []string{"-ctkd", "q4_0", "-ctvd", "q4_0", "-ub", "512"}}
	a.settle()
	fp := (&Supervisor{}).mtpSeed(seed, bonfireGGUF, a.FitAsk)
	need := func(f fit.Footprint, ctx int) int {
		v, _, err := f.Need(fit.Shape{Slots: 1, CtxPerSlot: ctx, KVType: "q4_0"})
		if err != nil {
			t.Fatal(err)
		}
		return int(v)
	}
	if old := need(seed, 65536); old < 13800 || old > 13810 {
		t.Fatalf("the plain seed moved: %d", old)
	}
	for _, c := range []int{65536, 81920, 98304, 131072} {
		t.Logf("%6d: %d MiB (was %d)", c, need(fp, c), need(seed, c))
	}
	got := need(fp, 65536)
	if got < 14414-100 || got > 14414+100 {
		t.Fatalf("estimate at 64k %d MiB, measured 14414", got)
	}
	// without a head the seed stays as it was
	if same := (&Supervisor{}).mtpSeed(seed, bonfireGGUF, FitAsk{}); need(same, 65536) != need(seed, 65536) {
		t.Fatal("a mind without draft-mtp changed")
	}
}
