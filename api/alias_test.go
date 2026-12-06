package api_test

import (
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/internal/testkit"
	"github.com/CharlesMod/easyEngine/internal/tokens"
	"github.com/CharlesMod/easyEngine/run"
)

type aliasEnv struct {
	e      *testkit.Env
	sup    *run.Supervisor
	main   *httptest.Server
	alias  *httptest.Server
	master string
	paired string
	hits   atomic.Int32
}

// aliasServer is a tokened engine with a main listener and an alias bound to mind "campfire",
// laid on a fake model server; one token store behind both.
func aliasServer(t *testing.T) *aliasEnv {
	t.Helper()
	testkit.SkipWindows(t)
	ae := &aliasEnv{}
	st := tokens.Open(t.TempDir())
	var err error
	if ae.master, err = st.Master(); err != nil {
		t.Fatal(err)
	}
	if _, ae.paired, err = st.Issue("kitchen"); err != nil {
		t.Fatal(err)
	}
	ae.e = testkit.New(t)
	ae.e.InstallFake()
	ae.sup = ae.e.StartSup(ae.e.Config())
	testkit.WaitPhase(t, ae.sup, "ready", 15*time.Second)
	port := fakeMind(t, "campfire", &ae.hits)
	ae.sup.AdoptMind(run.Mind{Name: "campfire", Model: "cat-model-1", Phase: "ready", Port: port}, false)
	ae.sup.AdoptMind(run.Mind{Name: "other", Model: "cat-model-2", Phase: "ready", Port: port}, false)
	a := &api.API{S: ae.sup, AnyHost: true, Tokens: st}
	ae.main = httptest.NewServer(a.Handler())
	ae.alias = httptest.NewServer(a.AliasHandler("campfire", true, st, false))
	t.Cleanup(ae.main.Close)
	t.Cleanup(ae.alias.Close)
	return ae
}

func TestAliasMasterReachesTheMind(t *testing.T) {
	ae := aliasServer(t)
	h := with(csrf, bearer(ae.master), map[string]string{"X-Easy-Priority": "1", "Content-Type": "application/json"})
	for _, tc := range []struct{ path, want string }{
		{"/v1/chat/completions", "/v1/chat/completions"},
		{"/chat/completions", "/chat/completions"},
		{"/completion", "/completion"},
	} {
		for _, body := range []string{`{"messages":[]}`, `{"model":"something-else","messages":[]}`} {
			before := ae.hits.Load()
			c, b, _ := do(t, "POST", ae.alias.URL+tc.path, body, h)
			if c != 200 || !strings.Contains(b, `"mind":"campfire"`) || !strings.Contains(b, `"path":"`+tc.want+`"`) || ae.hits.Load() != before+1 {
				t.Errorf("%s %s: %d %s", tc.path, body, c, b)
			}
		}
	}
	if c, b, _ := do(t, "GET", ae.alias.URL+"/health", "", bearer(ae.master)); c != 200 || !strings.Contains(b, `"mind":"campfire"`) {
		t.Errorf("GET /health: %d %s", c, b)
	}
}

func TestAliasPairedTokenIsBoundAndScoped(t *testing.T) {
	ae := aliasServer(t)
	h := with(csrf, bearer(ae.paired), map[string]string{"Content-Type": "application/json"})
	c, b, _ := do(t, "POST", ae.alias.URL+"/v1/chat/completions", `{"model":"other","messages":[]}`, h)
	if c != 200 || !strings.Contains(b, `"mind":"campfire"`) {
		t.Errorf("paired chat on the alias: %d %s", c, b)
	}
	if c, _, _ := do(t, "GET", ae.alias.URL+"/engine/v1/status", "", bearer(ae.paired)); c != 200 {
		t.Errorf("paired status on the alias: %d", c)
	}
	for _, rq := range [][2]string{
		{"GET", "/minds/other/health"},
		{"POST", "/minds/campfire/v1/chat/completions"},
		{"GET", "/engine/v1/minds"},
		{"POST", "/engine/v1/minds"},
		{"POST", "/engine/v1/sleep"},
	} {
		c, b, _ := do(t, rq[0], ae.alias.URL+rq[1], `{"name":"x"}`, h)
		if c != 403 || !strings.Contains(b, "not_allowed") {
			t.Errorf("%s %s on the alias for a paired token: %d %s", rq[0], rq[1], c, b)
		}
	}
	// the dot segments that would climb out of the allow list stay refused
	if c, _, _ := do(t, "POST", ae.alias.URL+"/v1/../minds/other/v1/chat/completions", `{}`, h); c != 403 {
		t.Errorf("dot segments: %d", c)
	}
	// a token that is no one's is no one's on the alias
	if c, _, _ := do(t, "POST", ae.alias.URL+"/v1/chat/completions", `{}`, with(csrf, bearer("nope"))); c != 401 {
		t.Errorf("unknown token: %d", c)
	}
}

func TestAliasNeedsTheToken(t *testing.T) {
	ae := aliasServer(t)
	for _, rq := range [][2]string{{"POST", "/v1/chat/completions"}, {"GET", "/v1/models"}, {"GET", "/engine/v1/status"}} {
		if c, b, _ := do(t, rq[0], ae.alias.URL+rq[1], `{}`, csrf); c != 401 {
			t.Errorf("%s %s with no token: %d %s", rq[0], rq[1], c, b)
		}
	}
	// hello needs none, and says the engine wants a token
	if c, b, _ := do(t, "GET", ae.alias.URL+"/engine/v1/hello", "", nil); c != 200 || !strings.Contains(b, `"token_required":true`) {
		t.Errorf("hello: %d %s", c, b)
	}
}

func TestAliasWakesASleepingMind(t *testing.T) {
	ae := aliasServer(t)
	// named, not laid: the call is the event that wakes it. The fake engine has no card to lay it
	// on, so the waking fails, but the attempt is the proof it was made through the door.
	ae.sup.Register(run.MindAsk{Name: "nap", Sleep: true, Cards: []int{0}})
	nap := httptest.NewServer((&api.API{S: ae.sup, AnyHost: true, Tokens: tokenOK{"k": tokens.MasterID}}).AliasHandler("nap", true, tokenOK{"k": tokens.MasterID}, false))
	defer nap.Close()
	c, b, _ := do(t, "POST", nap.URL+"/v1/chat/completions", `{"messages":[]}`, with(csrf, bearer("k")))
	if c == 200 {
		t.Fatalf("a mind that cannot be laid answered: %s", b)
	}
	log, _ := os.ReadFile(filepath.Join(ae.e.Config().DataDir, "logs", "engine.log"))
	if !strings.Contains(string(log), "mind nap: ") {
		t.Errorf("no waking was attempted for the sleeping mind (%d %s); log:\n%s", c, b, log)
	}
	// a name that is no mind's is never woken
	none := httptest.NewServer((&api.API{S: ae.sup, AnyHost: true, Tokens: tokenOK{"k": tokens.MasterID}}).AliasHandler("ghost", true, tokenOK{"k": tokens.MasterID}, false))
	defer none.Close()
	if c, b, _ := do(t, "POST", none.URL+"/v1/chat/completions", `{}`, with(csrf, bearer("k"))); c != 404 || !strings.Contains(b, "mind_unknown") {
		t.Errorf("unknown mind: %d %s", c, b)
	}
}
