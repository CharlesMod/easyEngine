package run

// AdoptMind registers a mind that is already served at 127.0.0.1:port as laid, in the phase the
// record says. It starts no process and touches no card: for tests of the engine's routes to
// a mind (api/dispatch_test.go). sleep sets the ask's Sleep.
func (s *Supervisor) AdoptMind(m Mind, sleep bool) {
	s.minds.mu.Lock()
	defer s.minds.mu.Unlock()
	if s.minds.m == nil {
		s.minds.m = map[string]*mindRun{}
	}
	if s.minds.asks == nil {
		s.minds.asks = map[string]MindAsk{}
	}
	ready := make(chan struct{})
	if m.Phase != "starting" {
		close(ready)
	}
	if m.Shape.Slots == 0 {
		m.Shape.Slots = 1
	}
	if m.Phase != "stopped" {
		s.minds.m[m.Name] = &mindRun{Mind: m, ready: ready, drained: make(chan struct{}), inAir: map[int]int{}}
	}
	s.minds.asks[m.Name] = MindAsk{Name: m.Name, Model: m.Model, Path: m.Path, Cards: m.Cards, Sleep: sleep}
}
