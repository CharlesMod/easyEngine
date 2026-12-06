package run_test

import (
	"net/http"
	"testing"

	"github.com/CharlesMod/easyEngine/run"
)

func TestPriorityOf(t *testing.T) {
	cases := []struct {
		header, value string
		want          int
	}{
		{"", "", 0},
		{"X-Easy-Priority", "0", 0},
		{"X-Easy-Priority", "2", 2},
		{"X-Easy-Priority", "-5", 0},
		{"X-Easy-Priority", "keeper", 0},
		{"X-Easy-Priority", "urgent", 0},
		{"X-Easy-Priority", "interactive", 1},
		{"X-Easy-Priority", "main", 1},
		{"X-Easy-Priority", "worker", 2},
		{"X-Easy-Priority", "code", 2},
		{"X-Easy-Priority", "background", 3},
		{"X-Easy-Priority", "art", 3},
		{"X-Easy-Priority", "low", 3},
		{"X-Priority", "worker", 2},
		{"X-Priority", "interactive", 1},
	}
	for _, tc := range cases {
		h := http.Header{}
		if tc.header != "" {
			h.Set(tc.header, tc.value)
		}
		if got := run.PriorityOf(h); got != tc.want {
			t.Errorf("PriorityOf(%s=%q) = %d, want %d", tc.header, tc.value, got, tc.want)
		}
	}
	// X-Easy-Priority wins over X-Priority when both are set.
	h := http.Header{}
	h.Set("X-Easy-Priority", "keeper")
	h.Set("X-Priority", "background")
	if got := run.PriorityOf(h); got != 0 {
		t.Errorf("PriorityOf(X-Easy-Priority=keeper, X-Priority=background) = %d, want 0", got)
	}
}
