package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/CharlesMod/easyEngine/app"
	"github.com/CharlesMod/easyEngine/dirs"
	"github.com/CharlesMod/easyEngine/run"
)

// cmdYield forces an immediate, synchronous GPU release before a heavy game or
// GPU workload launches:
//
//	easy-engine yield [--hold 2m] [--reason "GTA VI"] [--no-save] [--url URL]
//	easy-engine yield --pid 12345 [--reason "GTA VI"]
//	easy-engine yield --release
//	easy-engine yield --status
//	easy-engine yield [--reason "GTA VI"] [--no-save] -- <game command> [args...]
func cmdYield(args []string) int {
	fs := newFlags("yield")
	urlFlag := fs.String("url", "", "engine base URL (default: discover via EASY_ENGINE_HOME, EASY_ENGINE_URL, or loopback 47610/47480)")
	hold := fs.Duration("hold", -1, "minimum duration to keep GPU yielded before handing off to auto-yield (default: 90s standalone, 0 when wrapping a command or --pid)")
	pid := fs.Int("pid", 0, "hold GPU yielded until this PID exits")
	reason := fs.String("reason", "", "reason recorded in engine logs")
	noSave := fs.Bool("no-save", false, "skip saving KV prompt cache slots for fastest unload")
	release := fs.Bool("release", false, "lift an active manual yield immediately")
	status := fs.Bool("status", false, "print current yield state and exit")
	asJSON := fs.Bool("json", false, "print raw JSON response")
	if fs.Parse(args) != nil {
		return 2
	}
	wrapCmd := fs.Args()

	tg, err := resolveYieldTarget(*urlFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, "yield:", err)
		return 1
	}

	if *status {
		res, err := doYieldReq(tg, http.MethodGet, nil)
		if err != nil {
			fmt.Fprintln(os.Stderr, "yield status:", err)
			return 1
		}
		printYieldResult(res, *asJSON)
		return 0
	}

	if *release {
		res, err := doYieldReq(tg, http.MethodDelete, nil)
		if err != nil {
			fmt.Fprintln(os.Stderr, "yield release:", err)
			return 1
		}
		printYieldResult(res, *asJSON)
		return 0
	}

	ask := run.YieldAsk{
		Reason:   strings.TrimSpace(*reason),
		Pid:      *pid,
		SkipSave: *noSave,
	}
	if len(wrapCmd) > 0 {
		if ask.Pid == 0 {
			ask.Pid = os.Getpid()
		}
		if ask.Reason == "" {
			ask.Reason = filepath.Base(wrapCmd[0])
		}
	}
	if *hold > 0 {
		ask.HoldS = int((*hold + time.Second - 1) / time.Second)
	} else if *hold == 0 {
		ask.HoldS = 0
	}

	res, err := doYieldReq(tg, http.MethodPost, &ask)
	if err != nil {
		fmt.Fprintln(os.Stderr, "yield:", err)
		return 1
	}

	if len(wrapCmd) == 0 {
		printYieldResult(res, *asJSON)
		return 0
	}

	// Wrapper mode: VRAM is now free; launch the game and release when it exits.
	defer func() {
		_, _ = doYieldReq(tg, http.MethodDelete, nil)
	}()

	cmd := exec.Command(wrapCmd[0], wrapCmd[1:]...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		fmt.Fprintf(os.Stderr, "yield: start %s: %v\n", wrapCmd[0], err)
		return 1
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		for sig := range sigCh {
			_ = cmd.Process.Signal(sig)
		}
	}()

	runErr := cmd.Wait()
	signal.Stop(sigCh)
	close(sigCh)

	if runErr != nil {
		var ee *exec.ExitError
		if errors.As(runErr, &ee) {
			return ee.ExitCode()
		}
		fmt.Fprintln(os.Stderr, "yield:", runErr)
		return 1
	}
	return 0
}

func parseYieldTargetURL(raw string) (app.Target, error) {
	u := strings.TrimSpace(raw)
	if !strings.Contains(u, "://") {
		u = "http://" + u
	}
	parsed, err := url.Parse(u)
	if err != nil {
		return app.Target{}, fmt.Errorf("invalid url %q: %w", raw, err)
	}
	host, portStr, err := net.SplitHostPort(parsed.Host)
	if err != nil {
		return app.Target{}, fmt.Errorf("invalid host:port in %q: %w", raw, err)
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port <= 0 {
		return app.Target{}, fmt.Errorf("invalid port in %q", raw)
	}
	return app.Target{Host: host, Port: port}, nil
}

func resolveYieldTarget(explicitURL string) (app.Target, error) {
	if u := strings.TrimSpace(explicitURL); u != "" {
		return parseYieldTargetURL(u)
	}
	if u := strings.TrimSpace(os.Getenv("EASY_ENGINE_URL")); u != "" {
		return parseYieldTargetURL(u)
	}
	if tg, ok := app.Find(dirs.Data()); ok {
		return tg, nil
	}
	// Fallback probe on standard local ports so game launch wrappers (e.g. Steam)
	// work without needing EASY_ENGINE_HOME exported.
	c := &http.Client{Timeout: 1500 * time.Millisecond}
	for _, port := range []int{47610, app.DefaultPort} {
		tg := app.Target{Host: "127.0.0.1", Port: port}
		req, err := tg.NewRequest(http.MethodGet, "/engine/v1/yield", nil)
		if err != nil {
			continue
		}
		resp, err := c.Do(req)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return tg, nil
			}
		}
	}
	return app.Target{}, errors.New("no running easy-engine found (set --url, EASY_ENGINE_URL, or EASY_ENGINE_HOME)")
}

func doYieldReq(tg app.Target, method string, ask *run.YieldAsk) (run.YieldResult, error) {
	var body io.Reader
	if ask != nil {
		b, err := json.Marshal(ask)
		if err != nil {
			return run.YieldResult{}, err
		}
		body = bytes.NewReader(b)
	}
	req, err := tg.NewRequest(method, "/engine/v1/yield", body)
	if err != nil {
		return run.YieldResult{}, err
	}
	if ask != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	// Stopping a 27B model + saving KV cache can take several seconds; allow plenty of time.
	c := &http.Client{Timeout: 45 * time.Second}
	resp, err := c.Do(req)
	if err != nil {
		return run.YieldResult{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return run.YieldResult{}, err
	}
	if resp.StatusCode/100 != 2 {
		return run.YieldResult{}, fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(raw)))
	}
	var out run.YieldResult
	if err := json.Unmarshal(raw, &out); err != nil {
		return run.YieldResult{}, fmt.Errorf("bad reply: %w (%s)", err, strings.TrimSpace(string(raw)))
	}
	return out, nil
}

func printYieldResult(r run.YieldResult, asJSON bool) {
	if asJSON {
		b, _ := json.MarshalIndent(r, "", "  ")
		fmt.Println(string(b))
		return
	}
	switch r.Status {
	case "yielded":
		stopped := "none"
		if len(r.Stopped) > 0 {
			stopped = strings.Join(r.Stopped, ", ")
		}
		extra := ""
		if !r.HeldUntil.IsZero() {
			extra += " until " + r.HeldUntil.Local().Format("15:04:05")
		}
		if r.WatchPID > 0 {
			extra += fmt.Sprintf(" (pid %d)", r.WatchPID)
		}
		fmt.Printf("yielded (%s): stopped [%s] in %d ms%s\n", r.Reason, stopped, r.ElapsedMs, extra)
	case "released":
		fmt.Printf("released (%s) in %d ms (away=%v)\n", r.Reason, r.ElapsedMs, r.Away)
	default:
		fmt.Printf("idle (away=%v)\n", r.Away)
	}
}
