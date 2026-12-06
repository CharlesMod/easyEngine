package api

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/internal/tokens"
	"github.com/CharlesMod/easyEngine/run"
)

// Dispatch by the OpenAI "model" field (docs/ENGINE.md section 7m): a client that can point at
// one base_url only (an agent framework, IDE, or generic OpenAI SDK) picks a mind by naming it
// in the body of a completion, and inspects minds via GET /v1/models and GET /v1/models/{id}.
// Only a caller that may already reach /minds/* is dispatched: the master token, or this machine's
// own caller on a loopback listener. A paired token (or an --open caller from another machine)
// gets the engine's own model as before. A mind that is not laid is never laid by a name in a body.

// openaiError writes a standard OpenAI-compatible JSON error envelope while keeping
// easyEngine's machine-readable error code and optional Retry-After header.
func openaiError(w http.ResponseWriter, status int, typ, code, msg string, retryAfterS int) {
	w.Header().Set("Content-Type", "application/json")
	if retryAfterS > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(retryAfterS))
	}
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    typ,
			"code":    code,
		},
	})
}

// mindCaller reports whether the caller may reach /minds/*.
func mindCaller(r *http.Request) bool {
	switch ClientID(r.Context()) {
	case tokens.MasterID:
		return true
	case ClientLoopback:
		return true
	case ClientOpen:
		return peerLocal(r)
	}
	return false
}

// dispatchPath: the OpenAI routes whose body "model" may name a mind. Returns the route as
// the mind's own server knows it.
func dispatchPath(p string) (string, bool) {
	switch p {
	case "/v1/chat/completions", "/chat/completions":
		return "/v1/chat/completions", true
	case "/v1/completions", "/completions":
		return "/v1/completions", true
	case "/v1/embeddings", "/embeddings":
		return "/v1/embeddings", true
	}
	return "", false
}

// mindModelEntry formats one hosted mind as an OpenAI /v1/models entry.
func mindModelEntry(m run.Mind) map[string]any {
	ctxLen := m.CtxPerSlot
	if ctxLen == 0 {
		ctxLen = m.Shape.CtxPerSlot
	}
	if ctxLen == 0 {
		ctxLen = m.CtxMax
	}
	created := int64(0)
	if !m.Started.IsZero() {
		created = m.Started.Unix()
	}
	entry := map[string]any{
		"id":       m.Name,
		"object":   "model",
		"created":  created,
		"owned_by": "easy-engine",
		"meta": map[string]any{
			"phase":        m.Phase,
			"model":        m.Model,
			"cards":        m.Cards,
			"ctx_per_slot": m.CtxPerSlot,
			"ctx_max":      m.CtxMax,
			"ctx_floor":    m.CtxFloor,
		},
	}
	if ctxLen > 0 {
		entry["context_length"] = ctxLen
	}
	return entry
}

// mindFor names the mind a request's model field asks for: a mind of that name, else the one
// mind whose catalogue model that is. "" when none, when several share the catalogue model, or
// when it is the engine's own model.
func (a *API) mindFor(model string) string {
	model = strings.TrimSpace(model)
	if model == "" {
		return ""
	}
	if a.S.Status().Model == model {
		return "" // the engine's own mind
	}
	minds := a.S.Minds()
	for _, m := range minds {
		if m.Name == model {
			return m.Name
		}
	}
	found := ""
	for _, m := range minds {
		if m.Model == model {
			if found != "" {
				return ""
			}
			found = m.Name
		}
	}
	return found
}

// dispatchMind sends a completion or embedding naming a mind through the mind's proxy path;
// false when the request is not one (it is left untouched, its body intact, for the main route).
func (a *API) dispatchMind(w http.ResponseWriter, r *http.Request) bool {
	route, ok := dispatchPath(r.URL.Path)
	if !ok || r.Method != http.MethodPost || r.Body == nil || !mindCaller(r) {
		return false
	}
	// the body is read as the main route reads it (bounded in silence, time and size); a body
	// that does not arrive is answered here as it would be there. It is held on the request, so
	// the main route (or the mind's proxy) takes it from there.
	give, ok := a.readBody(w, r, localCaller(r))
	if !ok {
		return true
	}
	b := bodyOf(r)
	var in struct {
		Model string `json:"model"`
	}
	if json.Unmarshal(b, &in) != nil {
		give()
		return false
	}
	name := a.mindFor(in.Model)
	if name == "" {
		// On a minds-only engine (no own default model), give generic OpenAI clients
		// clean handling: default to the sole hosted mind when model is omitted, or return
		// a standard 404 model_not_found listing the minds that exist.
		if a.S.Status().Model == "" {
			minds := a.S.Minds()
			if len(minds) == 1 && strings.TrimSpace(in.Model) == "" {
				name = minds[0].Name
			} else if len(minds) > 0 && strings.TrimSpace(in.Model) != "" {
				give()
				names := make([]string, len(minds))
				for i, m := range minds {
					names[i] = m.Name
				}
				openaiError(w, http.StatusNotFound, "invalid_request_error", "model_not_found",
					fmt.Sprintf("model %q not found on this engine; available: %s", strings.TrimSpace(in.Model), strings.Join(names, ", ")), 0)
				return true
			}
		}
		if name == "" {
			give()
			return false
		}
	}
	defer give()
	r.URL.Path, r.URL.RawPath = "/minds/"+name+route, ""
	a.mindProxy(w, r)
	return true
}

// modelByID answers GET /v1/models/{id} (and /models/{id}) for generic OpenAI clients.
func (a *API) modelByID(w http.ResponseWriter, r *http.Request) {
	if !mindCaller(r) {
		a.proxy(w, r)
		return
	}
	id := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	if id == r.URL.Path {
		id = strings.TrimPrefix(r.URL.Path, "/models/")
	}
	id = strings.TrimSpace(id)
	if id == "" || strings.Contains(id, "/") {
		a.proxy(w, r)
		return
	}
	minds := a.S.Minds()
	if name := a.mindFor(id); name != "" {
		for _, m := range minds {
			if m.Name == name {
				writeJSON(w, http.StatusOK, mindModelEntry(m))
				return
			}
		}
	}
	if a.S.Status().Model == "" && len(minds) > 0 {
		names := make([]string, len(minds))
		for i, m := range minds {
			names[i] = m.Name
		}
		openaiError(w, http.StatusNotFound, "invalid_request_error", "model_not_found",
			fmt.Sprintf("model %q not found on this engine; available: %s", id, strings.Join(names, ", ")), 0)
		return
	}
	a.proxy(w, r)
}

// modelsWithMinds answers GET /v1/models: the engine's own answer, plus one entry a mind. The
// engine's reply is passed on untouched when it has no minds
// or the caller may not reach /minds. When minds exist but the own answer is not that (a minds-only
// engine answers 503), the minds alone are answered as a 200 list.
func (a *API) modelsWithMinds(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet || !mindCaller(r) {
		a.proxy(w, r)
		return
	}
	minds := a.S.Minds()
	if len(minds) == 0 {
		a.proxy(w, r)
		return
	}
	entries := func() []json.RawMessage {
		var out []json.RawMessage
		for _, ready := range []bool{true, false} {
			for _, m := range minds {
				if (m.Phase == "ready") != ready {
					continue
				}
				e, _ := json.Marshal(mindModelEntry(m))
				out = append(out, e)
			}
		}
		return out
	}
	rec := httptest.NewRecorder()
	a.proxy(rec, r)
	res := rec.Result()
	body := rec.Body.Bytes()
	var doc map[string]json.RawMessage
	var data []json.RawMessage
	if res.StatusCode == 200 && json.Unmarshal(body, &doc) == nil && json.Unmarshal(doc["data"], &data) == nil {
		doc["data"], _ = json.Marshal(append(data, entries()...))
		if nb, err := json.Marshal(doc); err == nil {
			body = nb
			res.Header.Del("Content-Length")
		}
	} else {
		// No own model (a minds-only engine answers 503): the minds are the list.
		nb, _ := json.Marshal(map[string]any{"object": "list", "data": entries()})
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		w.Write(nb)
		return
	}
	for k, v := range res.Header {
		w.Header()[k] = v
	}
	w.WriteHeader(res.StatusCode)
	w.Write(body)
}
