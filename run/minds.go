package run

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/CharlesMod/easyEngine/core/fit"
	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/lifecycle"
)

// Minds are models laid on cards a caller chooses (docs/ENGINE.md section 7m), each its own
// llama-server beside the engine's own mind: one on each card of a two-card machine, or one across
// both. The engine's own mind is untouched by them: it keeps its card, its clients and its yield,
// and counts what minds hold on its card as others. A mind is served at /minds/<name>/... and
// stops when asked, or with the engine.

// MindAsk is POST /engine/v1/minds: a name, and the fit ask it is laid by (its cards needed).
type MindAsk struct {
	Name string `json:"name"`
	FitAsk
}

// Mind is one mind, as GET /engine/v1/minds says it.
type Mind struct {
	Name    string         `json:"name"`
	Model   string         `json:"model,omitempty"`
	Path    string         `json:"path"`
	Cards   []int          `json:"cards"`
	Shape   fit.CardsShape `json:"shape"`
	Phase   string         `json:"phase"` // starting | ready | ended
	Why     string         `json:"why,omitempty"`
	Pid     int            `json:"pid,omitempty"`
	Port    int            `json:"port,omitempty"`
	Started time.Time      `json:"started"`
	Log     string         `json:"log"`
}

// MindError is a refusal of a mind, with the fit that refused it where there is one.
type MindError struct {
	Status int
	Code   string
	Msg    string
	Fit    *CardFit
}

func (e *MindError) Error() string { return e.Msg }

type mindRun struct {
	Mind
	proc  *lifecycle.Proc
	ready chan struct{} // closed once the phase leaves "starting"
}

type mindReg struct {
	mu sync.Mutex
	m  map[string]*mindRun
}

func (r *mindReg) byCard() map[int][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	on := map[int][]string{}
	for _, m := range r.m {
		if m.Phase == "ended" {
			continue
		}
		for _, c := range m.Cards {
			on[c] = append(on[c], m.Name)
		}
	}
	for _, v := range on {
		sort.Strings(v)
	}
	return on
}

var mindName = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,31}$`)

// Minds is GET /engine/v1/minds.
func (s *Supervisor) Minds() []Mind {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	out := []Mind{}
	for _, m := range s.minds.m {
		out = append(out, m.Mind)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// MindURL is where the proxy sends /minds/<name>/...; ok is false unless the mind is ready.
func (s *Supervisor) MindURL(name string) (string, bool) {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	m, ok := s.minds.m[name]
	if !ok || m.Phase != "ready" {
		return "", false
	}
	return fmt.Sprintf("http://127.0.0.1:%d", m.Port), true
}

// anyServer is the llama-server of the installed build, else of any build unpacked under backends/.
func (s *Supervisor) anyServer() string {
	s.mu.Lock()
	be, tag := s.st.Backend, s.st.Build
	s.mu.Unlock()
	if be != "" {
		if bin := findServer(backendDir(s.dir, be, tag)); bin != "" {
			return bin
		}
	}
	return findServer(filepath.Join(s.dir, "backends"))
}

// StartMind is POST /engine/v1/minds. It answers once the mind is ready or has ended: the load
// finishing is the event it waits on, never a clock.
func (s *Supervisor) StartMind(ctx context.Context, a MindAsk) (Mind, error) {
	if !mindName.MatchString(a.Name) {
		return Mind{}, &MindError{Status: 400, Code: "bad_request", Msg: "a mind's name is 1 to 32 of a-z, 0-9 and -"}
	}
	if len(a.Cards) == 0 {
		return Mind{}, &MindError{Status: 400, Code: "bad_request", Msg: "name the cards to lay the mind on (cards)"}
	}
	s.minds.mu.Lock()
	if s.minds.m == nil {
		s.minds.m = map[string]*mindRun{}
	}
	if m, ok := s.minds.m[a.Name]; ok && m.Phase != "ended" {
		s.minds.mu.Unlock()
		return Mind{}, &MindError{Status: 409, Code: "conflict", Msg: "a mind of that name runs: stop it first"}
	}
	s.minds.mu.Unlock()
	ans, err := s.Fit(ctx, a.FitAsk)
	if err != nil {
		if errors.Is(err, ErrNoFitModel) {
			return Mind{}, &MindError{Status: 404, Code: "model_unknown", Msg: err.Error()}
		}
		return Mind{}, err
	}
	cf := ans.Across
	if len(ans.Alone) > 0 {
		cf = &ans.Alone[0]
	}
	if cf == nil || cf.Fits != "yes" {
		return Mind{}, &MindError{Status: 409, Code: "too_big", Msg: "it does not fit those cards: " + cf.Why, Fit: cf}
	}
	if ans.Path == "" {
		return Mind{}, &MindError{Status: 409, Code: "not_installed", Msg: "the model is not on this machine: install it, or name its file (path)"}
	}
	bin := s.anyServer()
	if bin == "" {
		return Mind{}, &MindError{Status: 409, Code: "no_backend", Msg: "no llama.cpp build is installed"}
	}
	pic, _, _, err := s.cardsNow(ctx)
	if err != nil {
		return Mind{}, err
	}
	var uuids []string
	for _, c := range a.Cards {
		ad, ok := adapterOf(pic.Adapters, c)
		if !ok || ad.UUID == "" {
			return Mind{}, &MindError{Status: 409, Code: "card_unknown", Msg: fmt.Sprintf("card %d has no id to hold a server to", c)}
		}
		uuids = append(uuids, ad.UUID)
	}
	port, err := freePort()
	if err != nil {
		return Mind{}, err
	}
	shape := *cf.Shape
	known := knownFlags(bin, s.cfg.ExtraEnv)
	args, _ := BuildArgs(ans.Path, shape.Shape, "127.0.0.1", port, a.Name, known, nil)
	args = append(args, fit.CardsArgs(shape)[len(fit.Args(shape.Shape)):]...)
	env := append(append([]string{}, s.cfg.ExtraEnv...), "CUDA_VISIBLE_DEVICES="+strings.Join(uuids, ","))
	logPath := filepath.Join(s.dir, "logs", "mind-"+a.Name+".log")
	os.MkdirAll(filepath.Dir(logPath), 0o755)
	sink, err := lifecycle.OpenLog(logPath)
	if err != nil {
		return Mind{}, err
	}
	mr := &mindRun{Mind: Mind{Name: a.Name, Model: ans.Model, Path: ans.Path, Cards: append([]int(nil), a.Cards...), Shape: shape,
		Phase: "starting", Port: port, Started: time.Now(), Log: logPath}, ready: make(chan struct{})}
	url := fmt.Sprintf("http://127.0.0.1:%d", port)
	var once sync.Once
	settle := func(phase, why string) {
		once.Do(func() {
			s.minds.mu.Lock()
			mr.Phase, mr.Why = phase, why
			m := mr.Mind
			s.minds.mu.Unlock()
			s.say("minds", m.Name, m)
			close(mr.ready)
		})
	}
	listening := false
	asking := make(chan struct{}, 1)
	// watchdog for silence: a mind's server that says nothing for LoadTimeout while loading has hung
	quiet := host.NewSilence(s.cfg.LoadTimeout, func() { settle("ended", "the server said nothing while loading") })
	sink.OnLine(func(l string) {
		quiet.Heard()
		if !listening && saysListening(l) {
			listening = true
		}
		if !listening {
			return
		}
		select { // one /health a line at most, and only while none is asked
		case asking <- struct{}{}:
			go func() {
				defer func() { <-asking }()
				// Clock: a timeout on one call (the server's own /health, on this machine).
				c := &http.Client{Timeout: 5 * time.Second}
				if r, err := c.Get(url + "/health"); err == nil {
					r.Body.Close()
					if r.StatusCode == 200 {
						quiet.Stop()
						settle("ready", "")
					}
				}
			}()
		default:
		}
	})
	s.logf("mind %s: CUDA_VISIBLE_DEVICES=%s %s %s", a.Name, strings.Join(uuids, ","), bin, strings.Join(args, " "))
	proc, err := s.cfg.Group.Launch(lifecycle.Spec{Name: "llama-server", Path: bin, Args: args, Dir: filepath.Dir(bin), Env: llamaEnv(bin, env), Log: sink})
	if err != nil {
		quiet.Stop()
		sink.Close()
		return Mind{}, err
	}
	s.minds.mu.Lock()
	mr.proc, mr.Pid = proc, proc.Pid
	s.minds.m[a.Name] = mr
	s.minds.mu.Unlock()
	s.say("minds", a.Name, mr.Mind)
	go func() {
		<-proc.Done()
		quiet.Stop()
		sink.Close()
		settle("ended", "the server ended while loading: "+lastLine(proc.Tail()))
		s.minds.mu.Lock()
		still := s.minds.m[mr.Name] == mr
		if mr.Phase != "ended" {
			mr.Phase, mr.Why = "ended", "the server ended"
		}
		m := mr.Mind
		s.minds.mu.Unlock()
		if still { // a mind stopped by StopMind is already said gone
			s.say("minds", m.Name, m)
		}
	}()
	select {
	case <-mr.ready:
	case <-ctx.Done(): // the caller left; the mind goes on loading
	}
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	return mr.Mind, nil
}

// StopMind is DELETE /engine/v1/minds/<name>: the server is stopped and the mind said gone.
func (s *Supervisor) StopMind(name string) error {
	s.minds.mu.Lock()
	m, ok := s.minds.m[name]
	if ok {
		delete(s.minds.m, name)
	}
	s.minds.mu.Unlock()
	if !ok {
		return &MindError{Status: 404, Code: "mind_unknown", Msg: "no mind of that name"}
	}
	if m.proc != nil && !m.proc.Exited() {
		m.proc.Stop(10 * time.Second) // the lifecycle's own grace before a kill
	}
	s.sayGone("minds", name)
	return nil
}
