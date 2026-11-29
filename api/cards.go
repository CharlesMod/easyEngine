package api

import (
	"context"
	"errors"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"

	"github.com/CharlesMod/easyEngine/run"
)

// More than one card (docs/ENGINE.md section 7m): GET cards, POST fit, GET and POST minds,
// DELETE minds/<name>; and the proxy to a mind at /minds/<name>/... The engine's own routes and
// its own mind are as they were. These are for this machine and the owner's key only: a paired
// token is not let through (scope.go).

// cardsRoute answers the multi-card names; false when name is none of them.
func (a *API) cardsRoute(w http.ResponseWriter, r *http.Request, ctx context.Context, name string, need func(string) bool) bool {
	switch {
	case name == "cards":
		if need("GET") {
			c, err := a.S.Cards(ctx)
			if err != nil {
				fail(w, 500, err.Error())
				return true
			}
			writeJSON(w, 200, c)
		}
	case name == "fit":
		if need("POST") {
			var in run.FitAsk
			if err := decode(r, &in); err != nil || (in.Model == "") == (in.Path == "") {
				failCode(w, 400, "bad_request", "body must be {\"model\": catalog id | \"path\": absolute GGUF path, \"ctx_per_slot\": n, \"slots\": n, \"kv_type\": t, \"cards\": [index, ...]}")
				return true
			}
			ans, err := a.S.Fit(ctx, in)
			if err != nil {
				if errors.Is(err, run.ErrNoFitModel) {
					failCode(w, 404, "model_unknown", err.Error())
					return true
				}
				fail(w, 500, err.Error())
				return true
			}
			writeJSON(w, 200, ans)
		}
	case name == "minds":
		switch r.Method {
		case "GET":
			writeJSON(w, 200, map[string]any{"minds": a.S.Minds()})
		case "POST":
			var in run.MindAsk
			if err := decode(r, &in); err != nil || (in.Model == "") == (in.Path == "") {
				failCode(w, 400, "bad_request", "body must be {\"name\": n, \"model\": id | \"path\": file, \"ctx_per_slot\": n, \"slots\": n, \"kv_type\": t, \"cards\": [index, ...]}")
				return true
			}
			m, err := a.S.StartMind(ctx, in)
			if err != nil {
				mindFail(w, err)
				return true
			}
			code := 200
			if m.Phase == "ended" {
				code = 502
			}
			writeJSON(w, code, m)
		default:
			w.Header().Set("Allow", "GET, POST")
			fail(w, http.StatusMethodNotAllowed, "use GET or POST")
		}
	case strings.HasPrefix(name, "minds/"):
		if need("DELETE") {
			if err := a.S.StopMind(strings.TrimPrefix(name, "minds/")); err != nil {
				mindFail(w, err)
				return true
			}
			w.WriteHeader(http.StatusNoContent)
		}
	default:
		return false
	}
	return true
}

func mindFail(w http.ResponseWriter, err error) {
	var me *run.MindError
	if !errors.As(err, &me) {
		fail(w, 500, err.Error())
		return
	}
	body := map[string]any{"error": me.Msg, "code": me.Code}
	if me.Fit != nil {
		body["fit"] = me.Fit
	}
	writeJSON(w, me.Status, body)
}

// mindProxy sends /minds/<name>/<rest> to that mind's server as /<rest>.
func (a *API) mindProxy(w http.ResponseWriter, r *http.Request) {
	rest := strings.TrimPrefix(r.URL.Path, "/minds/")
	name, path, _ := strings.Cut(rest, "/")
	base, ok := a.S.MindURL(name)
	if !ok {
		failCode(w, 404, "mind_unknown", "no mind of that name is ready (GET /engine/v1/minds)")
		return
	}
	u, err := url.Parse(base)
	if err != nil {
		fail(w, 500, err.Error())
		return
	}
	p := httputil.NewSingleHostReverseProxy(u)
	p.FlushInterval = -1 // a streamed reply is passed on as it comes
	r2 := r.Clone(r.Context())
	r2.URL.Path = "/" + path
	r2.Header.Del("Authorization")
	p.ServeHTTP(w, r2)
}
