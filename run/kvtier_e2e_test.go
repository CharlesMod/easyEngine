//go:build !windows

package run_test

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/run"
)

// TestKVTierMainServerPressureShrinkPreParksAndRestoresContext verifies end-to-end that an active
// X-Context-Key session served by the main llama-server is pre-parked to disk before a VRAM
// pressure shrink stops the server, persists park-index.json + park-<hash>.bin under <data>/contexts,
// and transparently restores (X-Easy-Context-State: ram_restored, cache_n > 0) after the smaller
// server comes up.
func TestKVTierMainServerPressureShrinkPreParksAndRestoresContext(t *testing.T) {
	e := testkit.New(t)
	s := ctxSup(t, e, nil)
	a := &api.API{S: s}
	h := a.Handler()

	sendWithKey := func(key, prompt string) (state string, cacheN int) {
		t.Helper()
		body, _ := json.Marshal(map[string]any{
			"messages": []map[string]string{{"role": "user", "content": prompt}},
		})
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1/v1/chat/completions", bytes.NewReader(body))
		req.RemoteAddr = "127.0.0.1:12345"
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(run.ContextKeyHeader, key)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("completion status=%d body=%s", rec.Code, rec.Body.String())
		}
		var out struct {
			Timings struct {
				CacheN int `json:"cache_n"`
			} `json:"timings"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("decode reply: %v", err)
		}
		return rec.Header().Get(run.ContextStateHeader), out.Timings.CacheN
	}

	// Prompt > 1024 bytes => > 256 tokens (>= minParkTokens) so parking saves it.
	prompt := strings.Repeat("alpha-token ", 180)
	st1, _ := sendWithKey("session-alpha", prompt)
	if st1 != "cold" {
		t.Fatalf("first call X-Easy-Context-State = %q, want cold", st1)
	}
	st2, cache2 := sendWithKey("session-alpha", prompt+"followup")
	if st2 != "vram_hit" || cache2 <= 0 {
		t.Fatalf("second call state=%q cache_n=%d, want vram_hit and cache_n>0", st2, cache2)
	}

	// Trigger a real VRAM pressure shrink: easyEngine pre-parks session-alpha before stopping!
	shrinkNow(t, e, s)

	// Verify park-index.json was persisted across the shrink.
	idxPath := filepath.Join(e.Data, "contexts", "park-index.json")
	if _, err := os.Stat(idxPath); err != nil {
		t.Fatalf("expected park-index.json persisted across shrink: %v", err)
	}

	// After the shrunk server comes back, session-alpha transparently restores from disk!
	st3, cache3 := sendWithKey("session-alpha", prompt+"after-shrink")
	if st3 != "ram_restored" {
		t.Fatalf("post-shrink state = %q, want ram_restored", st3)
	}
	if cache3 <= 0 {
		t.Fatalf("post-shrink cache_n = %d, want > 0 after KV restore", cache3)
	}
}
