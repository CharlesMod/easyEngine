package api_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/run"
)

// fakeMind is a model server that says which path it was called on and with what model.
func fakeMind(t *testing.T, tag string, hits *atomic.Int32) int {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost { // not the engine's reads of /slots
			hits.Add(1)
		}
		b, _ := io.ReadAll(r.Body)
		io.WriteString(w, `{"mind":"`+tag+`","path":"`+r.URL.Path+`","body":`+strconv.Quote(string(b))+`}`)
	}))
	t.Cleanup(up.Close)
	u, _ := url.Parse(up.URL)
	p, _ := strconv.Atoi(u.Port())
	return p
}

type tokenOK map[string]string

func (c tokenOK) Check(b string) (string, bool) { id, ok := c[b]; return id, ok }

func TestDispatchByModel(t *testing.T) {
	e, s, srv := readyEnv(t)
	_ = e
	var hits atomic.Int32
	port := fakeMind(t, "scribe", &hits)
	s.AdoptMind(run.Mind{Name: "scribe", Model: "cat-model-1", Phase: "ready", Port: port, Cards: []int{1}}, false)
	s.AdoptMind(run.Mind{Name: "twin-a", Model: "twin", Phase: "ready", Port: port}, false)
	s.AdoptMind(run.Mind{Name: "twin-b", Model: "twin", Phase: "ready", Port: port}, false)
	s.AdoptMind(run.Mind{Name: "cold", Model: "cat-model-2", Phase: "stopped"}, false)
	hdr := map[string]string{"Content-Type": "application/json"}

	for _, tc := range []struct{ path, model, want string }{
		{"/v1/chat/completions", "scribe", "/v1/chat/completions"},
		{"/chat/completions", "scribe", "/v1/chat/completions"},
		{"/v1/completions", "cat-model-1", "/v1/completions"},
		{"/completions", "cat-model-1", "/v1/completions"},
	} {
		c, body, _ := do(t, "POST", srv.URL+tc.path, `{"model":"`+tc.model+`","messages":[]}`, hdr)
		var got struct{ Mind, Path, Body string }
		json.Unmarshal([]byte(body), &got)
		if c != 200 || got.Mind != "scribe" || got.Path != tc.want || !strings.Contains(got.Body, tc.model) {
			t.Errorf("%s model %s: %d %s", tc.path, tc.model, c, body)
		}
	}

	// named, laid by no one: 404 mind_unknown, and nothing is laid
	c, body, _ := do(t, "POST", srv.URL+"/v1/chat/completions", `{"model":"cold"}`, hdr)
	if c != 404 || !strings.Contains(body, "mind_unknown") {
		t.Errorf("named not ready: %d %s", c, body)
	}
	for _, m := range s.Minds() {
		if m.Name == "cold" && m.Phase != "stopped" {
			t.Errorf("a name in a body laid a mind: %+v", m)
		}
	}

	// the catalogue id of two minds is ambiguous: the engine's own mind answers (not a mind)
	before := hits.Load()
	// an unknown model, no model, a bad body: today's route
	for _, b := range []string{`{"model":"twin"}`, `{"model":"nothing-by-that-name"}`, `{"messages":[]}`, `not json`} {
		do(t, "POST", srv.URL+"/v1/chat/completions", b, hdr)
		if hits.Load() != before {
			t.Fatalf("a call that names no mind reached a mind: %s", b)
		}
	}
	// the main route still works for an unknown model (the fake serves any body)
	if c, _, _ := do(t, "POST", srv.URL+"/v1/chat/completions", `{"model":"nothing-by-that-name","messages":[]}`, hdr); c >= 500 && c != 503 {
		t.Errorf("unknown model: %d", c)
	}
}

func TestDispatchPairedTokenKeepsToday(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	e.InstallFake()
	s := e.StartSup(e.Config())
	testkit.WaitPhase(t, s, "ready", 15*time.Second)
	var hits atomic.Int32
	port := fakeMind(t, "scribe", &hits)
	s.AdoptMind(run.Mind{Name: "scribe", Model: "cat-model-1", Phase: "ready", Port: port}, false)
	a := &api.API{S: s, AnyHost: true, Tokens: tokenOK{"master-key": "master", "paired-key": "game"}}
	srv := httptest.NewServer(a.Handler())
	t.Cleanup(srv.Close)

	// the master token is dispatched; a paired token is not (and its /v1/models has no minds)
	_, mb, _ := do(t, "POST", srv.URL+"/v1/chat/completions", `{"model":"scribe"}`, map[string]string{"Authorization": "Bearer master-key", "X-Easy-Engine": "1"})
	if !strings.Contains(mb, `"mind":"scribe"`) {
		t.Fatalf("master not dispatched: %s", mb)
	}
	before := hits.Load()
	do(t, "POST", srv.URL+"/v1/chat/completions", `{"model":"scribe"}`, map[string]string{"Authorization": "Bearer paired-key", "X-Easy-Engine": "1"})
	if hits.Load() != before {
		t.Errorf("a paired token was sent to a mind")
	}
	_, pm, _ := do(t, "GET", srv.URL+"/v1/models", "", map[string]string{"Authorization": "Bearer paired-key"})
	if strings.Contains(pm, "easy-engine") && strings.Contains(pm, `"scribe"`) {
		t.Errorf("paired /v1/models lists minds: %s", pm)
	}
	_, mm, _ := do(t, "GET", srv.URL+"/v1/models", "", map[string]string{"Authorization": "Bearer master-key"})
	if !strings.Contains(mm, `"id":"scribe"`) {
		t.Errorf("master /v1/models lacks the mind: %s", mm)
	}
}

func TestModelsListsMinds(t *testing.T) {
	_, s, srv := readyEnv(t)
	c, plain, h1 := do(t, "GET", srv.URL+"/v1/models", "", nil)
	if c != 200 {
		t.Fatalf("models: %d %s", c, plain)
	}
	_, plain2, _ := do(t, "GET", srv.URL+"/models", "", nil)
	if plain2 != plain {
		t.Errorf("/models differs from /v1/models:\n%s\n%s", plain, plain2)
	}
	s.AdoptMind(run.Mind{Name: "asleep", Model: "m2", Phase: "stopped", Cards: []int{0}}, true)
	s.AdoptMind(run.Mind{Name: "scribe", Model: "m1", Phase: "ready", Port: 1, Cards: []int{1}}, false)
	c, with, _ := do(t, "GET", srv.URL+"/v1/models", "", nil)
	if c != 200 {
		t.Fatalf("models with minds: %d %s", c, with)
	}
	var a, b struct {
		Data []map[string]any `json:"data"`
	}
	json.Unmarshal([]byte(plain), &a)
	json.Unmarshal([]byte(with), &b)
	n := len(a.Data)
	if len(b.Data) != n+2 {
		t.Fatalf("want %d entries, got %d: %s", n+2, len(b.Data), with)
	}
	first, second := b.Data[n], b.Data[n+1]
	if first["id"] != "scribe" || second["id"] != "asleep" || first["object"] != "model" || first["owned_by"] != "easy-engine" {
		t.Errorf("entries: %v %v", first, second)
	}
	meta, _ := first["meta"].(map[string]any)
	if meta["phase"] != "ready" || meta["model"] != "m1" {
		t.Errorf("meta: %v", meta)
	}
	if h1.Get("Content-Type") == "" {
		t.Errorf("no content type")
	}
}

func TestModelsMindsOnly(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	s, srv := serve(t, e, e.Config())
	if c, body, _ := do(t, "GET", srv.URL+"/v1/models", "", nil); c == 200 {
		t.Fatalf("want a non-200 with no own model and no minds: %d %s", c, body)
	}
	s.AdoptMind(run.Mind{Name: "asleep", Model: "m2", Phase: "stopped", Cards: []int{0}}, true)
	s.AdoptMind(run.Mind{Name: "scribe", Model: "m1", Phase: "ready", Port: 1, Cards: []int{1}}, false)
	for _, path := range []string{"/v1/models", "/models"} {
		c, body, h := do(t, "GET", srv.URL+path, "", nil)
		if c != 200 {
			t.Fatalf("%s: %d %s", path, c, body)
		}
		var d struct {
			Object string           `json:"object"`
			Data   []map[string]any `json:"data"`
		}
		if err := json.Unmarshal([]byte(body), &d); err != nil || d.Object != "list" || len(d.Data) != 2 {
			t.Fatalf("%s: %v %s", path, err, body)
		}
		if d.Data[0]["id"] != "scribe" || d.Data[1]["id"] != "asleep" || d.Data[0]["object"] != "model" || d.Data[0]["owned_by"] != "easy-engine" {
			t.Errorf("entries: %v", d.Data)
		}
		if h.Get("Content-Type") == "" {
			t.Errorf("no content type")
		}
	}
}

func TestGenericOpenAIEndpoint(t *testing.T) {
	testkit.SkipWindows(t)
	e := testkit.New(t)
	s, srv := serve(t, e, e.Config())
	var hits atomic.Int32
	port := fakeMind(t, "bonfire", &hits)
	s.AdoptMind(run.Mind{Name: "bonfire", Model: "qwen4", Phase: "ready", Port: port, Cards: []int{0}, Shape: fit.CardsShape{Shape: fit.Shape{Slots: 2, CtxPerSlot: 65536}}}, false)
	hdr := map[string]string{"Content-Type": "application/json"}

	// GET /v1/models/{id} returns an OpenAI model object with context_length
	c, body, _ := do(t, "GET", srv.URL+"/v1/models/bonfire", "", nil)
	if c != 200 {
		t.Fatalf("GET /v1/models/bonfire: %d %s", c, body)
	}
	var m map[string]any
	if err := json.Unmarshal([]byte(body), &m); err != nil || m["id"] != "bonfire" || m["object"] != "model" || int(m["context_length"].(float64)) != 65536 {
		t.Fatalf("unexpected model entry: %s", body)
	}

	// GET /v1/models/{missing} returns OpenAI 404 model_not_found naming available minds
	c, body, _ = do(t, "GET", srv.URL+"/v1/models/missing", "", nil)
	if c != 404 || !strings.Contains(body, `"code":"model_not_found"`) || !strings.Contains(body, "bonfire") {
		t.Fatalf("GET /v1/models/missing: %d %s", c, body)
	}

	// POST /v1/embeddings dispatches by model
	c, body, _ = do(t, "POST", srv.URL+"/v1/embeddings", `{"model":"bonfire","input":"hello"}`, hdr)
	if c != 200 || !strings.Contains(body, `"/v1/embeddings"`) {
		t.Fatalf("POST /v1/embeddings: %d %s", c, body)
	}

	// Minds-only engine defaults empty model to the sole hosted mind
	c, body, _ = do(t, "POST", srv.URL+"/v1/chat/completions", `{"messages":[]}`, hdr)
	if c != 200 || !strings.Contains(body, `"mind":"bonfire"`) {
		t.Fatalf("sole mind default: %d %s", c, body)
	}

	// Minds-only engine returns OpenAI 404 model_not_found on unknown model
	c, body, _ = do(t, "POST", srv.URL+"/v1/chat/completions", `{"model":"ghost","messages":[]}`, hdr)
	if c != 404 || !strings.Contains(body, `"code":"model_not_found"`) || !strings.Contains(body, `"type":"invalid_request_error"`) {
		t.Fatalf("unknown model on minds-only: %d %s", c, body)
	}

	// Named priority classes in run.PriorityOf
	for raw, want := range map[string]int{
		"": 0, "0": 0, "-3": 0, "keeper": 0, "urgent": 0,
		"1": 1, "interactive": 1, "main": 1, "HIGH": 1,
		"2": 2, "worker": 2, "code": 2, "normal": 2,
		"3": 3, "background": 3, "art": 3, "low": 3, "batch": 3,
	} {
		h := http.Header{}
		if raw != "" {
			h.Set(run.PriorityHeader, raw)
		}
		if got := run.PriorityOf(h); got != want {
			t.Errorf("PriorityOf(%q) = %d, want %d", raw, got, want)
		}
	}
	fb := http.Header{}
	fb.Set("X-Priority", "worker")
	if got := run.PriorityOf(fb); got != 2 {
		t.Errorf("PriorityOf(X-Priority: worker) = %d, want 2", got)
	}
}
