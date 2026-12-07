//go:build !windows

package run_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/internal/testkit"
)

func TestInstallBackendOnly(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)

	bin, err := os.ReadFile(testkit.FakeLlama(t))
	if err != nil {
		t.Fatal(err)
	}
	const tag = "b10-easy1"
	arch := tgz(t, map[string][]byte{"llama-" + tag + "/llama-server": bin})
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		w.Write(arch)
	}))
	t.Cleanup(srv.Close)

	e.Cat = &catalog.Catalog{
		Llama: []catalog.LlamaCpp{{
			Tag: tag, Repo: "CharlesMod/llama.cpp", Patched: true,
			Assets: []catalog.Asset{{
				ID: "cpu-test", OS: runtime.GOOS, Arch: runtime.GOARCH, Accel: "cpu",
				URL: srv.URL + "/cpu-test.tar.gz", SHA256: sum(arch), Size: int64(len(arch)),
			}},
		}},
	}

	cfg := e.Config()
	cfg.NoAutoStart = true
	s := e.StartSup(cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	if err := s.InstallBackendSync(ctx, ""); err != nil {
		t.Fatalf("InstallBackendSync: %v", err)
	}
	st := s.Status()
	if st.Backend != "cpu-test" {
		t.Fatalf("selected backend = %q, want cpu-test", st.Backend)
	}
	if st.Model != "" {
		t.Fatalf("expected no catalog model selected, got %q", st.Model)
	}
	if !exists(filepath.Join(e.Data, "backends", "cpu-test@"+tag, ".installed")) {
		t.Fatalf("expected .installed marker for cpu-test@%s", tag)
	}
	if hits != 1 {
		t.Fatalf("expected 1 download hit, got %d", hits)
	}

	// Second call is a no-op (no re-download).
	if err := s.InstallBackendSync(ctx, ""); err != nil {
		t.Fatalf("second InstallBackendSync: %v", err)
	}
	if hits != 1 {
		t.Fatalf("expected second InstallBackendSync not to re-download, hits=%d", hits)
	}

	// Explicit unknown backend fails cleanly.
	if err := s.InstallBackendSync(ctx, "does-not-exist"); err == nil {
		t.Fatal("expected error for unknown backend")
	}
}
