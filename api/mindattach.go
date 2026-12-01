package api

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/run"
)

// A mind's attach (run/mindseats.go): POST /minds/<name>/engine/v1/attach takes the engine's own
// attach body ({name, hold, profile}) and answers its view; with hold the answer stays open as
// NDJSON (the view, then {"end": word}) and its close is the leave. DELETE
// /minds/<name>/engine/v1/attach/<id> leaves too. A call naming X-Easy-Client of such an
// attachment has its id_slot (the client's own number, from 0) sent to the mind's slot it stands for.

// mindAttachRoute answers a mind's attach routes; false when path is not one.
func (a *API) mindAttachRoute(w http.ResponseWriter, r *http.Request, mind, path string) bool {
	switch {
	case path == "engine/v1/attach":
		if r.Method != http.MethodPost {
			failCode(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST only")
			return true
		}
		a.mindAttach(w, r, mind)
		return true
	case strings.HasPrefix(path, "engine/v1/attach/"):
		if r.Method != http.MethodDelete {
			failCode(w, http.StatusMethodNotAllowed, "method_not_allowed", "DELETE only")
			return true
		}
		id := strings.TrimPrefix(path, "engine/v1/attach/")
		if ce := a.S.MindLeave(mind, id, identity(r), localCaller(r), false); ce != nil {
			clientFail(w, ce)
			return true
		}
		w.WriteHeader(http.StatusNoContent)
		return true
	}
	return false
}

func (a *API) mindAttach(w http.ResponseWriter, r *http.Request, mind string) {
	var in struct {
		Name    string       `json:"name"`
		Hold    bool         `json:"hold"`
		Profile *run.Profile `json:"profile"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&in); err != nil {
		fail(w, http.StatusBadRequest, "the attach body is not JSON: "+err.Error())
		return
	}
	if len(in.Name) > 256 {
		fail(w, http.StatusBadRequest, "name over 256 bytes")
		return
	}
	prof := run.Profile{}
	if in.Profile != nil {
		prof = *in.Profile
	}
	id := identity(r)
	v, done, word, ce := a.S.MindAttach(mind, in.Name, id, localCaller(r), prof)
	if ce != nil {
		clientFail(w, ce)
		return
	}
	if !in.Hold { // it stays until DELETE, the mind's stop, or the engine's end
		writeJSON(w, http.StatusOK, v)
		return
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	rc := http.NewResponseController(w)
	enc := json.NewEncoder(w)
	enc.Encode(v)
	rc.Flush()
	select {
	case <-done:
		enc.Encode(map[string]string{"end": word()})
		rc.Flush()
	case <-r.Context().Done():
		a.S.MindLeave(mind, v.Attachment, id, true, true)
	case <-a.S.Hub().Done():
		enc.Encode(map[string]string{"end": "engine_ending"})
		rc.Flush()
	}
}

// mindSeat sends a call of a mind attachment (X-Easy-Client) to its slot: the body's id_slot,
// the client's own number, becomes the mind's. It answers the slot and who the call counts as;
// ok false after it answered itself (an unknown attachment, a slot out of its range).
func (a *API) mindSeat(w http.ResponseWriter, r *http.Request, mind, att string) (slot int, client string, ok bool) {
	slot, client = askedSlot(r), healthClient(r, att)
	if att == "" || r.Body == nil {
		return slot, client, true
	}
	es, who, known, ce := a.S.MindSeat(mind, att, slot)
	if !known {
		failCode(w, http.StatusNotFound, "attachment_unknown", "no attachment "+att+" on mind "+mind+" (POST /minds/"+mind+"/engine/v1/attach)")
		return 0, "", false
	}
	if ce != nil {
		clientFail(w, ce)
		return 0, "", false
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, maxSamplerBody))
	r.Body.Close()
	if err != nil {
		fail(w, http.StatusBadRequest, "could not read the request body: "+err.Error())
		return 0, "", false
	}
	var m map[string]json.RawMessage
	if json.Unmarshal(body, &m) == nil {
		m["id_slot"] = json.RawMessage(strconv.Itoa(es))
		if out, err := json.Marshal(m); err == nil {
			body = out
		}
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	r.Header.Set("Content-Length", strconv.Itoa(len(body)))
	r.TransferEncoding = nil
	return es, who, true
}
