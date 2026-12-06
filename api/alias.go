package api

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path"
	"strings"
)

// An alias listener (serve --alias HOST:PORT=MIND, docs/ENGINE.md section 7m): a second address
// of the same engine on which the model routes mean one named mind. A client that was written
// for one engine and one base URL (a game mod, say) keeps its address, its token and its
// pairing, and is answered by the mind. The gate is the main listener's (the same token store,
// the same scope), judged on the path as it was sent; only after it, a model route is served as
// /minds/MIND/<same path> (the door, a sleeping mind's waking and X-Easy-Priority included),
// for every caller the gate let in. Everything else (the /engine/v1 routes, the setup page) is
// the main listener's own handler.

// AliasHandler is the handler of an alias listener bound to mind. anyHost, tokens and open are
// that listener's own (as AnyHost, Tokens and Open are the main one's); the rest of the API is shared.
func (a *API) AliasHandler(mind string, anyHost bool, tokens Checker, open bool) http.Handler {
	main := a.mux()
	return a.gateFor(listenerPolicy{anyHost: anyHost, tokens: tokens, open: open}, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		route, ok := aliasRoute(r)
		if !ok {
			if r.Method == http.MethodGet && a.S != nil {
				switch path.Clean("/" + r.URL.Path) {
				case "/engine/v1/hello", "/engine/v1/status":
					a.aliasFace(w, r, main, mind)
					return
				}
			}
			main.ServeHTTP(w, r)
			return
		}
		local := localCaller(r)
		if r.Method == http.MethodPost {
			// a body is read as the main route reads it (bounded in silence, time and size), and
			// a caller from another machine has its media refused as there (proxy.go)
			if !local {
				if why := mediaRefusal(r); why != "" {
					clientFail(w, mediaRefused(why))
					return
				}
			}
			give, ok := a.readBody(w, r, local)
			if !ok {
				return
			}
			defer give()
			if !local {
				if why := unscannable(bodyOf(r)); why != "" {
					badRequest(w, why)
					return
				}
				if found, why := mediaIn(bodyOf(r)); found {
					clientFail(w, mediaRefused(why))
					return
				}
				if textOnlyChatPath(route) {
					if why := textOnlyChat(bodyOf(r)); why != "" {
						clientFail(w, mediaRefused(why))
						return
					}
				}
			}
		}
		r.URL.Path, r.URL.RawPath = "/minds/"+mind+route, ""
		a.mindProxy(w, r)
	}))
}

// aliasRoute returns the cleaned path of a request that is a model route (the paired token's
// allow list, scope.go), which an alias serves by its mind.
func aliasRoute(r *http.Request) (string, bool) {
	c := path.Clean("/" + r.URL.Path)
	switch {
	case r.Method == http.MethodPost && proxyPost[c]:
		return c, true
	case r.Method == http.MethodGet && proxyGet[c]:
		return c, true
	}
	return "", false
}

// ParseAlias splits one --alias value, HOST:PORT=MIND.
func ParseAlias(s string) (hostport, mind string, ok bool) {
	i := strings.LastIndex(s, "=")
	if i <= 0 || i == len(s)-1 {
		return "", "", false
	}
	return s[:i], s[i+1:], true
}

// aliasFace answers hello and status on an alias as the old single-model engine did: the main
// handler's answer (its gate, its reduction for a paired token, every other field) with the model,
// the phase and the shape the bound mind's. A mind asleep or stopped that wakes on a call (Sleep,
// Turns) reads "ready". The engine's own "stopping" and a refusal stay as they were.
func (a *API) aliasFace(w http.ResponseWriter, r *http.Request, main http.Handler, mind string) {
	rec := httptest.NewRecorder()
	main.ServeHTTP(rec, r)
	body := rec.Body.Bytes()
	var doc map[string]any
	model, phase, shape, ok := a.S.MindFace(mind)
	if rec.Code == http.StatusOK && ok && json.Unmarshal(body, &doc) == nil && doc != nil {
		if doc["phase"] != "stopping" {
			doc["phase"] = phase
			if _, has := doc["message"]; has {
				doc["message"] = map[string]string{"ready": "Ready", "loading": "Loading", "sleeping": "Model not loaded"}[phase]
			}
		}
		doc["model_name"] = model
		doc["model_codename"], doc["model_codename_full"] = "", ""
		if _, has := doc["model_id"]; has || path.Base(r.URL.Path) == "hello" {
			doc["model_id"] = model
		}
		if path.Base(r.URL.Path) == "status" {
			doc["model"] = model
			if shape.Slots > 0 {
				doc["shape"] = shape
			}
		}
		if b, err := json.Marshal(doc); err == nil {
			body = b
		}
	}
	for k, v := range rec.Header() {
		if k != "Content-Length" {
			w.Header()[k] = v
		}
	}
	w.WriteHeader(rec.Code)
	w.Write(body)
}
