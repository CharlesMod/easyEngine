package api

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"

	"github.com/CharlesMod/easyEngine/internal/tokens"
)

// Cache health (run/health.go): every completion reply's own timings (llama-server's cache_n,
// prompt_n, predicted_n, in a whole reply or in a stream's last event) are counted against the
// mind, the client and the slot it was for. GET /engine/v1/health says the counts.

// replyTimings is the timings object of a llama-server completion reply.
type replyTimings struct {
	CacheN             int     `json:"cache_n"`
	PromptN            int     `json:"prompt_n"`
	PromptMS           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMS        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
}

// timingsTap passes a reply body through and, once it is read to its end or closed, hands done
// the last timings it carried. It keeps only the body's tail: the timings come last.
type timingsTap struct {
	rc   io.ReadCloser
	tail []byte
	done func(replyTimings)
	once sync.Once
}

const tapTail = 64 << 10

func (t *timingsTap) Read(p []byte) (int, error) {
	n, err := t.rc.Read(p)
	if n > 0 {
		t.tail = append(t.tail, p[:n]...)
		if len(t.tail) > 2*tapTail {
			t.tail = append(t.tail[:0], t.tail[len(t.tail)-tapTail:]...)
		}
	}
	if err == io.EOF {
		t.fire()
	}
	return n, err
}

func (t *timingsTap) Close() error {
	t.fire()
	return t.rc.Close()
}

func (t *timingsTap) fire() {
	t.once.Do(func() {
		key := []byte(`"timings":`)
		i := bytes.LastIndex(t.tail, key)
		if i < 0 {
			return
		}
		var tm replyTimings
		if json.NewDecoder(bytes.NewReader(t.tail[i+len(key):])).Decode(&tm) != nil {
			return
		}
		if tm.CacheN+tm.PromptN > 0 {
			t.done(tm)
		}
		t.tail = nil
	})
}

// tapHealth is a ModifyResponse that counts an answered completion's timings for mind, client
// and slot, after base (nil: none).
func (a *API) tapHealth(base func(*http.Response) error, mind, client string, slot int) func(*http.Response) error {
	return func(resp *http.Response) error {
		if base != nil {
			if err := base(resp); err != nil {
				return err
			}
		}
		if resp.StatusCode == http.StatusOK && resp.Header.Get("Content-Encoding") == "" {
			resp.Body = &timingsTap{rc: resp.Body, done: func(t replyTimings) {
				a.S.HealthCall(mind, client, slot, t.CacheN, t.PromptN, t.PredictedN)
				var prefillTokS, decodeTokS float64
				if t.PromptN >= 16 {
					if t.PromptPerSecond > 0 {
						prefillTokS = t.PromptPerSecond
					} else if t.PromptMS > 0 {
						prefillTokS = float64(t.PromptN) / (t.PromptMS / 1000.0)
					}
				}
				if t.PredictedN >= 8 {
					if t.PredictedPerSecond > 0 {
						decodeTokS = t.PredictedPerSecond
					} else if t.PredictedMS > 0 {
						decodeTokS = float64(t.PredictedN) / (t.PredictedMS / 1000.0)
					}
				}
				if prefillTokS > 0 || decodeTokS > 0 {
					a.S.RecordMindPerf(mind, prefillTokS, decodeTokS)
				}
			}}
		}
		return nil
	}
}

// askedSlot is the id_slot a completion request names (-1: none), its body put back as it was.
func askedSlot(r *http.Request) int {
	if r.Body == nil || r.Body == http.NoBody {
		return -1
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, maxSamplerBody))
	r.Body.Close()
	r.Body = io.NopCloser(bytes.NewReader(body))
	if err != nil {
		return -1
	}
	var q struct {
		Slot *int `json:"id_slot"`
	}
	if json.Unmarshal(body, &q) != nil || q.Slot == nil || *q.Slot < 0 {
		return -1
	}
	return *q.Slot
}

// healthClient is who a completion is counted for: the caller (identity) and, when it named
// one, its attachment (X-Easy-Client).
func healthClient(r *http.Request, att string) string {
	id := identity(r)
	if att != "" {
		return id + "/" + att
	}
	return id
}

// health is GET /engine/v1/health: every mind's figures; a paired client reads only its own.
func (a *API) health(w http.ResponseWriter, r *http.Request) {
	var only func(string) bool
	switch id := ClientID(r.Context()); {
	case localCaller(r), id == tokens.MasterID, id == ClientLoopback, id == ClientPage:
	default:
		me := identity(r)
		only = func(c string) bool { return c == me || strings.HasPrefix(c, me+"/") }
	}
	writeJSON(w, 200, a.S.HealthOf(only))
}
