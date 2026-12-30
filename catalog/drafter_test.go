package catalog

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCatalogDrafterOptionalAndValidated(t *testing.T) {
	// Embedded catalog (without drafters) continues to parse and validate cleanly.
	base, err := Parse(embedded)
	if err != nil {
		t.Fatalf("embedded catalog failed: %v", err)
	}

	// Adding a model with a valid draft-dflash2 drafter succeeds and is discoverable via DrafterFor.
	sha := strings.Repeat("a", 64)
	valid := Model{
		ID:     "qwen4-35b-test",
		Name:   "Qwen4 35B A3B Test",
		File:   "qwen4-35b.gguf",
		Size:   20 << 30,
		MoE:    true,
		Drafter: &Drafter{
			Type:       "draft-dflash2",
			File:       "qwen4-35b-dflash2.gguf",
			URL:        "https://example.com/qwen4-35b-dflash2.gguf",
			SHA256:     sha,
			Size:       336753056,
			LoadMiB:    384,
			DefaultMax: 8,
		},
	}
	cat2, err := base.WithModels([]Model{valid})
	if err != nil {
		t.Fatalf("WithModels valid drafter: %v", err)
	}
	got, ok := cat2.DrafterFor("qwen4-35b-dflash2.gguf")
	if !ok || got.ID != valid.ID || got.Drafter == nil || got.Drafter.Type != "draft-dflash2" {
		t.Fatalf("DrafterFor mismatch: ok=%v got=%+v", ok, got)
	}

	// Round-trip through JSON preserves drafter fields cleanly.
	raw, err := json.Marshal(cat2)
	if err != nil {
		t.Fatal(err)
	}
	reparsed, err := Parse(raw)
	if err != nil {
		t.Fatalf("reparse catalog with drafter: %v", err)
	}
	if _, ok := reparsed.DrafterFor("qwen4-35b-dflash2.gguf"); !ok {
		t.Fatal("reparsed catalog lost DrafterFor")
	}

	// Reject bad drafter types, path traversal, file collision, and bad default_max.
	badCases := []struct {
		name string
		mod  func(*Model)
		want string
	}{
		{"bad-type", func(m *Model) { m.Drafter.Type = "draft-unknown" }, "unsupported drafter type"},
		{"traversal-file", func(m *Model) { m.Drafter.File = "../evil.gguf" }, "not a plain name"},
		{"collides-model", func(m *Model) { m.Drafter.File = m.File }, "is the model file"},
		{"bad-max", func(m *Model) { m.Drafter.DefaultMax = 999 }, "default_max"},
		{"negative-load", func(m *Model) { m.Drafter.LoadMiB = -5 }, "load_mib"},
	}
	for _, tc := range badCases {
		m := valid
		d := *valid.Drafter
		m.Drafter = &d
		tc.mod(&m)
		if _, err := base.WithModels([]Model{m}); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err=%v, want substring %q", tc.name, err, tc.want)
		}
	}
}
