package api

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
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

// mindProxy sends /minds/<name>/<rest> to that mind's server as /<rest>. A completion waits its
// turn at the mind's door (one a slot, X-Easy-Priority first); one too long for a slot of a mind
// laid with "shape": "free" re-forms the mind to wider slots and is sent again.
func (a *API) mindProxy(w http.ResponseWriter, r *http.Request) {
	rest := strings.TrimPrefix(r.URL.Path, "/minds/")
	name, path, _ := strings.Cut(rest, "/")
	if path == "prepare" || path == "engine/v1/prepare" {
		a.mindPrepareRoute(w, r, name)
		return
	}
	var body []byte
	if r.Body != nil && r.Method == http.MethodPost {
		body, _ = io.ReadAll(io.LimitReader(r.Body, maxSamplerBody))
	}
	widened := false
	for {
		if r.Method == http.MethodPost {
			r.Body, r.ContentLength = io.NopCloser(bytes.NewReader(body)), int64(len(body))
		}
		o := a.mindOnce(w, r, name, path, !widened, body)
		switch {
		case o.again:
			continue
		case o.need > 0:
			widened = true
			if a.S.Widen(name, o.need) {
				continue
			}
			for k, v := range o.head {
				w.Header()[k] = v
			}
			w.WriteHeader(o.status)
			w.Write(o.reply)
		}
		return
	}
}

func (a *API) mindPrepareRoute(w http.ResponseWriter, r *http.Request, mind string) {
	switch r.Method {
	case http.MethodGet:
		st := a.S.MindParkStatus(mind)
		if !st.Ready {
			writeJSON(w, http.StatusServiceUnavailable, st)
			return
		}
		writeJSON(w, http.StatusOK, st)
	case http.MethodPost:
		var in struct {
			Key      string `json:"key"`
			Seed     string `json:"seed"`
			Priority *int   `json:"priority,omitempty"`
		}
		if r.Body != nil {
			_ = json.NewDecoder(io.LimitReader(r.Body, 16<<10)).Decode(&in)
		}
		if in.Key == "" {
			in.Key = strings.TrimSpace(r.Header.Get(run.ContextKeyHeader))
		}
		if in.Seed == "" {
			in.Seed = strings.TrimSpace(r.Header.Get(run.ContextSeedHeader))
		}
		prio := run.PriorityOf(r.Header)
		if in.Priority != nil && *in.Priority >= 0 {
			prio = *in.Priority
		}
		res := a.S.MindPreloadContext(r.Context(), mind, in.Key, in.Seed, prio)
		if res.State == "not_ready" {
			writeJSON(w, http.StatusServiceUnavailable, res)
			return
		}
		if res.State != "" {
			w.Header().Set(run.ContextStateHeader, res.State)
		}
		writeJSON(w, http.StatusOK, res)
	default:
		w.Header().Set("Allow", "GET, POST")
		failCode(w, http.StatusMethodNotAllowed, "method_not_allowed", "use GET or POST")
	}
}

type mindTry struct {
	again  bool // the mind began re-forming while the call waited its turn: to the door again
	need   int  // the prompt's tokens, when it did not fit a slot and the mind may widen
	status int
	head   http.Header
	reply  []byte
}

var errWiden = errors.New("the prompt does not fit a slot")

func (a *API) mindOnce(w http.ResponseWriter, r *http.Request, name, path string, mayWiden bool, body []byte) (o mindTry) {
	// the door: a call to a mind being laid or re-formed waits here, then is counted in the air
	base, leave, ok := a.S.MindEnter(run.WithPriority(r.Context(), run.PriorityOf(r.Header)), name)
	if !ok {
		if a.S.MindsAway() {
			openaiError(w, 503, "unavailable_error", "minds_away", "the minds have given way to another program on the card; try again", 5)
			return
		}
		if me := a.S.MindNoRoom(name); me != nil && me.Fit != nil {
			openaiError(w, 503, "unavailable_error", "mind_no_room", fmt.Sprintf("mind %s does not fit its cards now: it needs %d MiB and %d MiB are free on them; it will load once the room is there", name, me.Fit.NeedMiB, me.Fit.FreeMiB), 5)
			return
		}
		openaiError(w, 404, "invalid_request_error", "mind_unknown", "no mind of that name is ready (GET /v1/models)", 0)
		return
	}
	defer leave()
	u, err := url.Parse(base)
	if err != nil {
		fail(w, 500, err.Error())
		return
	}
	if strings.HasPrefix(path, "engine/v1/attach") { // a held attachment is not a call in the air
		done := a.S.MindHold(name) // but a sleeping mind stays up until the attachment stands (or has gone)
		leave()
		defer done()
	}
	if a.mindAttachRoute(w, r, name, path) {
		return
	}
	r2 := r.Clone(r.Context())
	r2.URL.Path = "/" + path
	r2.Header.Del("Authorization")
	att := strings.TrimSpace(r2.Header.Get(ClientHeader))
	r2.Header.Del(ClientHeader) // the engine's word, not the model server's
	prio := run.PriorityOf(r2.Header)
	r2.Header.Del(run.PriorityHeader)
	ctxKey := strings.TrimSpace(r2.Header.Get(run.ContextKeyHeader))
	r2.Header.Del(run.ContextKeyHeader)
	ctxSeed := strings.TrimSpace(r2.Header.Get(run.ContextSeedHeader))
	r2.Header.Del(run.ContextSeedHeader)
	saveSeedRaw := strings.TrimSpace(r2.Header.Get(run.ContextSaveSeedHeader))
	saveSeed := saveSeedRaw == "1" || strings.EqualFold(saveSeedRaw, "true")
	r2.Header.Del(run.ContextSaveSeedHeader)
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
		asked := askedSlot(r2)
		release, again, ok := a.S.MindAdmit(r2.Context(), name, prio, asked, run.EstimateTokens(body))
		if again {
			o.again = true
			return
		}
		if !ok {
			return // the caller left while it waited
		}
		defer release()
		respStatus := 0
		if ctxKey != "" {
			chosenSlot, ctxState, releaseCtx := a.S.MindPrepareContextWithOptions(r2.Context(), name, ctxKey, ctxSeed, asked, prio)
			defer func() {
				if saveSeed && respStatus >= 200 && respStatus < 300 && chosenSlot >= 0 {
					saveKey := ctxSeed
					if saveKey == "" {
						saveKey = ctxKey
					}
					_, _ = a.S.MindSaveSeed(context.Background(), name, saveKey, chosenSlot)
				}
				releaseCtx()
			}()
			if ctxState != "" {
				w.Header().Set(run.ContextStateHeader, ctxState)
			}
			if chosenSlot >= 0 && asked < 0 {
				if patched, err := injectIDSlot(r2, chosenSlot); err == nil && patched {
					slot = chosenSlot
				}
			}
		}
		r2.Header.Del("Accept-Encoding") // a compressed reply could not be read for its timings
		tap := a.tapHealth(nil, name, client, slot)
		p.ModifyResponse = func(resp *http.Response) error {
			respStatus = resp.StatusCode
			if mayWiden && resp.StatusCode == http.StatusBadRequest {
				b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
				resp.Body.Close()
				var e struct {
					Error struct {
						Type   string `json:"type"`
						Tokens int    `json:"n_prompt_tokens"`
					} `json:"error"`
				}
				if json.Unmarshal(b, &e) == nil && e.Error.Type == "exceed_context_size_error" && e.Error.Tokens > 0 {
					o.need, o.status, o.head, o.reply = e.Error.Tokens, resp.StatusCode, resp.Header.Clone(), b
					return errWiden
				}
				resp.Body = io.NopCloser(bytes.NewReader(b))
			}
			return tap(resp)
		}
		p.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
			if errors.Is(err, errWiden) {
				return // answered by mindProxy: widened and sent again, or this reply
			}
			w.WriteHeader(http.StatusBadGateway)
		}
	}
	p.ServeHTTP(w, r2)
	return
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

func injectIDSlot(r *http.Request, slot int) (bool, error) {
	if r == nil || r.Body == nil || slot < 0 {
		return false, nil
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxSamplerBody))
	r.Body.Close()
	if err != nil {
		return false, err
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		r.Body = io.NopCloser(bytes.NewReader(raw))
		return false, nil
	}
	obj["id_slot"] = json.RawMessage(strconv.Itoa(slot))
	out, err := json.Marshal(obj)
	if err != nil {
		r.Body = io.NopCloser(bytes.NewReader(raw))
		return false, err
	}
	r.Body = io.NopCloser(bytes.NewReader(out))
	r.ContentLength = int64(len(out))
	r.Header.Set("Content-Length", strconv.Itoa(len(out)))
	r.TransferEncoding = nil
	return true, nil
}
