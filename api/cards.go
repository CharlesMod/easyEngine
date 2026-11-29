package api

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/internal/legacy"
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
			if err := decode(r, &in); err != nil || (in.Model != "" && in.Path != "") {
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
	case strings.HasPrefix(name, "minds/") && strings.HasSuffix(name, "/shape"):
		if need("POST") {
			var in run.ShapeAsk
			if err := decode(r, &in); err != nil {
				failCode(w, 400, "bad_request", "body must be {\"slots\": n, \"ctx_per_slot\": n, \"drain_s\": bound for calls in the air}")
				return true
			}
			got, err := a.S.Reshape(strings.TrimSuffix(strings.TrimPrefix(name, "minds/"), "/shape"), in)
			if err != nil {
				mindFail(w, err)
				return true
			}
			code := 200
			if got.PutBack {
				code = 409
			}
			writeJSON(w, code, got)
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
	// the door: a call to a mind being re-formed waits here, then is counted in the air
	base, leave, ok := a.S.MindEnter(r.Context(), name)
	if !ok {
		failCode(w, 404, "mind_unknown", "no mind of that name is ready (GET /engine/v1/minds)")
		return
	}
	defer leave()
	u, err := url.Parse(base)
	if err != nil {
		fail(w, 500, err.Error())
		return
	}
	if strings.HasPrefix(path, "engine/v1/attach") { // a held attachment is not a call in the air
		leave()
	}
	if a.mindAttachRoute(w, r, name, path) {
		return
	}
	r2 := r.Clone(r.Context())
	r2.URL.Path = "/" + path
	r2.Header.Del("Authorization")
	att := strings.TrimSpace(r2.Header.Get(ClientHeader))
	r2.Header.Del(ClientHeader) // the engine's word, not the model server's
	if len(att) > 64 {
		att = "-"
	}
	if !a.mindSampler(w, r2, name) {
		return
	}
	p := httputil.NewSingleHostReverseProxy(u)
	p.FlushInterval = -1 // a streamed reply is passed on as it comes
	if r2.Method == http.MethodPost && completionPath(r2.URL.Path) {
		slot, client, ok := a.mindSeat(w, r2, name, att)
		if !ok {
			return
		}
		r2.Header.Del("Accept-Encoding") // a compressed reply could not be read for its timings
		p.ModifyResponse = a.tapHealth(nil, name, client, slot)
	}
	p.ServeHTTP(w, r2)
}

// mindSampler applies X-Easy-Sampler on a mind's completion route as the main route does
// (applySampler): the named profile of the catalogue model the mind is (official, rp, structured;
// none named is rp), under the engine's sampler policy, said in X-Easy-Sampler-Applied. False
// after it answered 400 itself.
func (a *API) mindSampler(w http.ResponseWriter, r *http.Request, name string) bool {
	asked := strings.ToLower(strings.TrimSpace(legacy.HeaderOr(r.Header, SamplerHeader, legacy.SamplerHeader)))
	r.Header.Del(SamplerHeader)
	legacy.StripRequest(r.Header)
	set := func(v string) { legacy.SetApplied(w.Header(), AppliedHeader, v) }
	if r.Method != http.MethodPost || !completionPath(r.URL.Path) {
		set("none;not-a-completion")
		return true
	}
	profiles, policy, dflt := a.S.MindSampler(name)
	if policy == run.PolicyOff {
		set("none;off")
		return true
	}
	if len(profiles) == 0 {
		set("none;" + policy + ";unknown-model")
		return true
	}
	pick := asked
	if pick == "" {
		pick = dflt // the mind's own default (official for the Hive's minds), else rp as for every client
	}
	if pick == "" {
		pick = catalog.ProfileRP
	}
	prof, ok := profiles[pick]
	if !ok {
		pick = catalog.ProfileRP
		if prof, ok = profiles[pick]; !ok {
			pick = catalog.ProfileOfficial
			prof, ok = profiles[pick]
		}
	}
	if !ok || r.Body == nil {
		set("none;" + policy + ";no-profile")
		return true
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxSamplerBody))
	r.Body.Close()
	if err != nil {
		fail(w, http.StatusBadRequest, "could not read the request body: "+err.Error())
		return false
	}
	if out, changed := RewriteSampler(body, policy, prof); changed {
		body = out
		set(pick + ";" + policy)
	} else {
		set("none;" + policy + ";body-not-json")
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	r.Header.Set("Content-Length", strconv.Itoa(len(body)))
	r.TransferEncoding = nil
	return true
}
