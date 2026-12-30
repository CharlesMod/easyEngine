package run

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/core/fit"
)

// writeTestDFlash2GGUF writes a minimal, structurally valid GGUF v3 file whose header mirrors a
// real DFlash2 block-diffusion drafter (arch=dflash, 5 SWA layers @ window=2048, block_size=8,
// 5 target_layers taps, conv_kernel_size=2, selector_rank=256) so tests never depend on external files.
func writeTestDFlash2GGUF(t *testing.T, dir, name string) string {
	t.Helper()
	var b bytes.Buffer
	wU32 := func(v uint32) { _ = binary.Write(&b, binary.LittleEndian, v) }
	wU64 := func(v uint64) { _ = binary.Write(&b, binary.LittleEndian, v) }
	wStr := func(s string) { wU64(uint64(len(s))); b.WriteString(s) }
	kvStr := func(k, v string) { wStr(k); wU32(8); wStr(v) }
	kvU32 := func(k string, v uint32) { wStr(k); wU32(4); wU32(v) }
	kvU32Arr := func(k string, vs []uint32) {
		wStr(k)
		wU32(9) // array
		wU32(4) // uint32
		wU64(uint64(len(vs)))
		for _, x := range vs {
			wU32(x)
		}
	}
	kvBoolArr := func(k string, vs []bool) {
		wStr(k)
		wU32(9) // array
		wU32(7) // bool
		wU64(uint64(len(vs)))
		for _, x := range vs {
			if x {
				b.WriteByte(1)
			} else {
				b.WriteByte(0)
			}
		}
	}

	// GGUF v3 header: magic "GGUF", version 3, 2 tensors, 14 kv entries.
	b.WriteString("GGUF")
	wU32(3)
	wU64(2)  // n_tensors
	wU64(14) // n_kv

	kvStr("general.architecture", "dflash")
	kvU32("dflash.block_count", 5)
	kvU32("dflash.context_length", 1048576)
	kvU32("dflash.embedding_length", 2048)
	kvU32("dflash.attention.head_count", 16)
	kvU32("dflash.attention.head_count_kv", 2)
	kvU32("dflash.attention.key_length", 128)
	kvU32("dflash.attention.value_length", 128)
	kvU32("dflash.block_size", 8)
	kvU32("dflash.conv_kernel_size", 2)
	kvU32("dflash.selector_rank", 256)
	kvU32Arr("dflash.target_layers", []uint32{20, 24, 28, 32, 36})
	kvU32("dflash.attention.sliding_window", 2048)
	kvBoolArr("dflash.attention.sliding_window_pattern", []bool{true, true, true, true, true})

	// Tensor 0: fc.weight (10240 x 2048, Q8_0 type=8 -> ~22.3 MiB)
	wStr("fc.weight")
	wU32(2)
	wU64(10240)
	wU64(2048)
	wU32(8)
	wU64(0)

	// Tensor 1: blk.0.ffn_gate.weight (2048 x 6144 x 20 equivalent ~256 MiB Q8_0 -> 2048 x 122880)
	wStr("blk.0.ffn_gate.weight")
	wU32(2)
	wU64(2048)
	wU64(122880)
	wU32(8)
	wU64(22282240)

	// Pad minimally so file is valid for header-only parsing.
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestDraftHeaderAndDFlash2FootprintSeed(t *testing.T) {
	dir := t.TempDir()
	draftPath := writeTestDFlash2GGUF(t, dir, "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")

	info, meta, err := readDraftHeader(draftPath)
	if err != nil {
		t.Fatalf("readDraftHeader: %v", err)
	}
	if meta.Arch != "dflash" || meta.BlockSize != 8 || meta.TargetLayers != 5 || !meta.HasConv || !meta.HasSelector {
		t.Fatalf("unexpected dflash2 meta: %+v", meta)
	}
	if meta.DetectedSpecType != "draft-dflash2" {
		t.Fatalf("DetectedSpecType = %q, want draft-dflash2", meta.DetectedSpecType)
	}
	if info.NLayer != 5 || info.SlidingWindow != 2048 || info.SWALayers != 5 {
		t.Fatalf("unexpected dflash2 GGUF info: %+v", info)
	}

	base := fit.Footprint{
		FixedMiB:    10000,
		WeightsMiB:  9800,
		PerTokenMiB: 0.02,
		KVType:      "q8_0",
	}

	// Default full GPU (-ngld all, -ctkd/-ctvd f16, nMax=8 from header):
	// SWA layers cap KV in StatePerSlotMiB rather than growing linearly in PerTokenMiB!
	aFull := MindAsk{
		Spec:  []string{"draft-dflash2"},
		Draft: draftPath,
		Args:  []string{"--spec-draft-n-max", "8", "-ctkd", "f16", "-ctvd", "f16", "-ub", "512"},
	}
	aFull.settle()
	fpFull := (&Supervisor{}).draftSeed(base, "", aFull.FitAsk)
	if fpFull.FixedMiB <= base.FixedMiB+250 {
		t.Fatalf("expected GPU drafter weights + compute overhead in FixedMiB, got %.1f vs base %.1f", fpFull.FixedMiB, base.FixedMiB)
	}
	if fpFull.PerTokenMiB != base.PerTokenMiB {
		t.Fatalf("all-SWA DFlash2 drafter should not inflate unbounded linear PerTokenMiB: got %.4f vs %.4f", fpFull.PerTokenMiB, base.PerTokenMiB)
	}
	if fpFull.StatePerSlotMiB <= 8 || fpFull.StatePerSlotMiB >= 14 {
		t.Fatalf("expected ~10 MiB SWA KV in StatePerSlotMiB for f16 window=2048, got %.2f", fpFull.StatePerSlotMiB)
	}

	// Quantized draft KV (-ctkd q4_0 -ctvd q4_0) shrinks SWA KV significantly vs f16.
	aQ4 := MindAsk{
		Spec:  []string{"draft-dflash2"},
		Draft: draftPath,
		Args:  []string{"--spec-draft-n-max", "8", "-ctkd", "q4_0", "-ctvd", "q4_0", "-ub", "512"},
	}
	aQ4.settle()
	fpQ4 := (&Supervisor{}).draftSeed(base, "", aQ4.FitAsk)
	if fpQ4.StatePerSlotMiB >= fpFull.StatePerSlotMiB*0.5 {
		t.Fatalf("expected q4_0 draft KV (%.2f) < half of f16 draft KV (%.2f)", fpQ4.StatePerSlotMiB, fpFull.StatePerSlotMiB)
	}

	// Higher --spec-draft-n-max (24 vs 8) increases compute/verification buffer footprint.
	aWide := MindAsk{
		Spec:  []string{"draft-dflash2"},
		Draft: draftPath,
		Args:  []string{"--spec-draft-n-max", "24", "-ctkd", "f16", "-ctvd", "f16", "-ub", "512"},
	}
	aWide.settle()
	fpWide := (&Supervisor{}).draftSeed(base, "", aWide.FitAsk)
	if fpWide.FixedMiB <= fpFull.FixedMiB+40 {
		t.Fatalf("expected nMax=24 FixedMiB (%.1f) > nMax=8 FixedMiB (%.1f) + 40", fpWide.FixedMiB, fpFull.FixedMiB)
	}

	// CPU-offloaded drafter (-ngld 0) moves drafter weights to HostMiB and keeps GPU FixedMiB small.
	aCPU := MindAsk{
		Spec:  []string{"draft-dflash2"},
		Draft: draftPath,
		Args:  []string{"-ngld", "0", "--spec-draft-n-max", "8"},
	}
	aCPU.settle()
	fpCPU := (&Supervisor{}).draftSeed(base, "", aCPU.FitAsk)
	if fpCPU.HostMiB <= base.HostMiB+200 {
		t.Fatalf("expected -ngld 0 drafter weights in HostMiB, got %.1f", fpCPU.HostMiB)
	}
	if fpCPU.FixedMiB >= fpFull.FixedMiB-200 {
		t.Fatalf("expected -ngld 0 GPU FixedMiB (%.1f) << full-GPU FixedMiB (%.1f)", fpCPU.FixedMiB, fpFull.FixedMiB)
	}
	if fpCPU.StatePerSlotMiB != 0 {
		t.Fatalf("expected -ngld 0 GPU SWA KV = 0, got %.2f", fpCPU.StatePerSlotMiB)
	}
}

func TestResolveMindSpecDFlash2AndMissingNotes(t *testing.T) {
	dir := t.TempDir()
	modelsDir := filepath.Join(dir, "models")
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	draftPath := writeTestDFlash2GGUF(t, modelsDir, "paired-dflash2.gguf")

	helpFull := ParseHelp(`
-m, --model FNAME                       model path
-c, --ctx-size N                        ctx size
--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,ngram-mod  spec type
--spec-draft-model, -md FNAME           draft model
--spec-draft-n-max N                    draft tokens
`)
	helpOld := ParseHelp(`
-m, --model FNAME                       model path
-c, --ctx-size N                        ctx size
-b, --batch-size N                      batch
-ub, --ubatch-size N                    ubatch
--spec-type none,draft-simple,ngram-mod spec type
`)

	sup := &Supervisor{dir: dir}
	cm := &catalog.Model{
		ID:   "qwen4",
		File: "qwen4.gguf",
		Drafter: &catalog.Drafter{
			Type:       "draft-dflash2",
			File:       "paired-dflash2.gguf",
			DefaultMax: 8,
		},
	}

	// 1. All 4 modern drafter types validate cleanly when drafter file exists and help supports them.
	for _, st := range []string{"draft-dflash", "draft-dflash2", "draft-dspark", "draft-eagle3"} {
		spec, dp, nmax, notes := sup.resolveMindSpec(MindAsk{Spec: []string{st}, Draft: draftPath}, "", helpFull, nil)
		if len(spec) != 1 || spec[0] != st || dp != draftPath || len(notes) != 0 {
			t.Errorf("%s: spec=%v dp=%q nmax=%d notes=%v", st, spec, dp, nmax, notes)
		}
	}

	// 2. Catalog-paired drafter auto-resolves from models/ when a.Draft is empty.
	spec, dp, nmax, notes := sup.resolveMindSpec(MindAsk{Spec: []string{"draft-dflash2"}}, "", helpFull, cm)
	if len(spec) != 1 || spec[0] != "draft-dflash2" || dp != draftPath || nmax != 8 || len(notes) != 0 {
		t.Fatalf("catalog pairing failed: spec=%v dp=%q nmax=%d notes=%v", spec, dp, nmax, notes)
	}

	// 3. Missing drafter file surfaces clear notes and drops the unsupported draft type without failing.
	specMiss, dpMiss, _, notesMiss := sup.resolveMindSpec(MindAsk{Spec: []string{"draft-dflash2", "ngram-mod"}, Draft: filepath.Join(dir, "nonexistent.gguf")}, "", helpFull, nil)
	if len(specMiss) != 1 || specMiss[0] != "ngram-mod" || dpMiss != "" {
		t.Fatalf("expected missing drafter to keep ngram-mod and clear draft path: spec=%v dp=%q", specMiss, dpMiss)
	}
	if len(notesMiss) == 0 || !strings.Contains(notesMiss[0], "is missing") {
		t.Fatalf("expected clear missing-drafter note, got %v", notesMiss)
	}

	// 4. Older llama-server without draft-dflash2 in --help skips safely with a clear note.
	specOld, dpOld, _, notesOld := sup.resolveMindSpec(MindAsk{Spec: []string{"draft-dflash2"}, Draft: draftPath}, "", helpOld, nil)
	if len(specOld) != 0 || dpOld != "" {
		t.Fatalf("old build should drop draft-dflash2: spec=%v dp=%q", specOld, dpOld)
	}
	if len(notesOld) == 0 || !strings.Contains(notesOld[0], "does not advertise") {
		t.Fatalf("expected unsupported-spec note, got %v", notesOld)
	}
}
