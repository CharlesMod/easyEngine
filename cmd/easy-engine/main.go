// easy-engine: the one-click local LLM runtime (see docs/ENGINE.md).
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/CharlesMod/easyEngine/api"
	"github.com/CharlesMod/easyEngine/app"
	"github.com/CharlesMod/easyEngine/dirs"
	"github.com/CharlesMod/easyEngine/event"
	"github.com/CharlesMod/easyEngine/host"
	"github.com/CharlesMod/easyEngine/internal/tokens"
	"github.com/CharlesMod/easyEngine/lifecycle"
	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/run"
	"github.com/CharlesMod/easyEngine/tray"
)

// version is set with -ldflags "-X main.version=...".
var version = "dev"

type pidList []int

func (p *pidList) String() string { return fmt.Sprint(*p) }
func (p *pidList) Set(v string) error {
	var n int
	if _, err := fmt.Sscan(v, &n); err != nil || n <= 0 {
		return fmt.Errorf("bad pid %q", v)
	}
	*p = append(*p, n)
	return nil
}

func usage() {
	fmt.Fprint(os.Stderr, `usage:
  easy-engine [app]   a tray icon, stays open and waits for a connection (settings in <data dir>/settings.json;
                        the serve flags below override it for one run)
  easy-engine serve   --profile F --parent-pid P [--port N] [--linger D] [--vision]
                        [--yield-to-games [--yield-except IDS] [--yield-ignore NAMES] [--yield-floor-mib N]
                         [--yield-min-mib N] [--yield-grace D] [--yield-steady D] [--yield-strict]]
  easy-engine setup   [--profile F]
  easy-engine token   [--new | --list | --revoke ID]
  easy-engine find    [--wait D] [--json]       engines that answer on this network (mDNS)
  easy-engine pair    [--approve CODE | --deny CODE]   pairing requests waiting at the running engine
  easy-engine probe   [--explain]
  easy-engine audit   [--json]                  detected CPU/GPU capabilities, NVLink/PCIe topology, and policy
  easy-engine tune    [--path GGUF | --model ID] [--cards 0,1] [--slots N] [--ctx N] [--kv TYPE] [--list | --reset] [--json]
                        A/B-B/A parity-gated calibration tournament saved into <data dir>/tune.json
  easy-engine plan    [--profile F]
  easy-engine gpu     [--profile F] [--host-pid N] [--json]
  easy-engine yield   [--hold D] [--pid N] [--reason TEXT] [--no-save] [--release | --status] [--url URL] [-- CMD...]
                        force an immediate GPU yield (wait until VRAM is free); with -- CMD..., hold until CMD exits
  easy-engine yield-look   (once, as JSON: what the yield sees on this machine)
  easy-engine install (--model ID | --backend-only) [--backend ID] [--yes]
  easy-engine import  PATH
  easy-engine import-build --id ID --tag TAG PATH   a llama-server built here (a file, or its folder) as build ID@TAG
  easy-engine status | stop
  easy-engine health  [--json]                  the prompt cache count of every mind: calls, reuse, misses and why
  easy-engine shape   <mind> [<slots> <ctx>]    say a mind's shape, or re-form it while the engine runs
  easy-engine version
`)
}

// main hands the app to tray.Main: macOS runs its UI loop on the main thread and the rest of
// the program in a goroutine; Linux and Windows just call it. Every other command (serve, the
// CLI) runs plainly: it shows no icon, so it starts no UI loop (a shell over ssh has none).
func main() {
	if len(os.Args) >= 2 && os.Args[1] != "app" {
		os.Exit(realMain())
	}
	var code int
	tray.Main(func() { code = realMain() })
	os.Exit(code)
}

func realMain() int {
	cmd, args := "app", os.Args[1:] // no command: the app
	implicit := len(os.Args) < 2
	if !implicit {
		cmd, args = os.Args[1], os.Args[2:]
	}
	switch cmd {
	case "app", "serve", "setup", "install", "import", "import-build", "token", "tune":
		// The engine deletes inside its data dir, so a dir it does not own is refused up front.
		if err := dirs.Check(); err != nil {
			fmt.Fprintln(os.Stderr, "easy-engine:", err)
			return 2
		}
	}
	var code int
	switch cmd {
	case "app":
		code = cmdApp(args, implicit)
	case "serve":
		code = cmdServe(args, false)
	case "setup":
		code = cmdServe(args, true)
	case "probe":
		code = cmdProbe(args)
	case "audit":
		code = cmdAudit(args)
	case "tune":
		code = cmdTune(args)
	case "plan":
		code = cmdPlan(args)
	case "gpu":
		code = cmdGPU(args)
	case "yield":
		code = cmdYield(args)
	case "yield-look":
		code = cmdYieldLook()
	case "install":
		code = cmdInstall(args)
	case "import":
		code = cmdImport(args)
	case "import-build":
		code = cmdImportBuild(args)
	case "token":
		code = cmdToken(args)
	case "find":
		code = cmdFind(args)
	case "pair":
		code = cmdPair(args)
	case "status":
		code = cmdStatus()
	case "health":
		code = cmdHealth(args)
	case "shape":
		code = cmdShape(args)
	case "stop":
		code = cmdStop()
	case "version", "--version", "-v":
		fmt.Println("easy-engine", version)
	default:
		usage()
		code = 2
	}
	return code
}

func newFlags(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	return fs
}

// splitList splits a comma-separated flag value, dropping empty items.
func splitList(s string) []string {
	var out []string
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f != "" {
			out = append(out, f)
		}
	}
	return out
}

func openBrowser(url string) {
	var c *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		c = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		c = exec.Command("open", url)
	default:
		c = exec.Command("xdg-open", url)
	}
	if err := c.Start(); err != nil {
		fmt.Fprintln(os.Stderr, "could not open a browser:", err, "- open", url, "yourself")
		return
	}
	go c.Wait()
}

func cmdProbe(args []string) int {
	fs := newFlags("probe")
	explain := fs.Bool("explain", false, "print detected hardware capabilities, topology, and auto-tuned parameters")
	if fs.Parse(args) != nil {
		return 2
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	hw, err := probe.Probe(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, "probe:", err)
		return 1
	}
	if *explain {
		return printAudit(run.AuditHardware(hw), false)
	}
	return printJSON(hw)
}

func cmdAudit(args []string) int {
	fs := newFlags("audit")
	asJSON := fs.Bool("json", false, "print raw JSON audit")
	if fs.Parse(args) != nil {
		return 2
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	hw, err := probe.Probe(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, "audit:", err)
		return 1
	}
	return printAudit(run.AuditHardware(hw), *asJSON)
}

func cmdTune(args []string) int {
	fs := newFlags("tune")
	model := fs.String("model", "", "installed model id to tune")
	path := fs.String("path", "", "GGUF or .basalt model file path to tune")
	backend := fs.String("backend", "", "backend preference: auto, llama, basalt, or tempest")
	backendBin := fs.String("backend-bin", "", "optional path to basalt or tempest executable")
	draftPath := fs.String("draft", "", "optional drafter GGUF file path for speculative challengers")
	specType := fs.String("spec", "", "optional speculative decoding type (draft-dflash2, draft-dflash, draft-dspark, draft-eagle3, draft-mtp, ngram-mod)")
	cardsRaw := fs.String("cards", "", "comma-separated GPU indices (default: auto)")
	slots := fs.Int("slots", 1, "parallel slots")
	ctxSize := fs.Int("ctx", 8192, "context tokens per slot")
	kv := fs.String("kv", "", "KV cache type (default: auto)")
	promptTokens := fs.Int("prompt-tokens", 0, "optional long-prompt probe depth in tokens (0 = fast default probes)")
	maxTokens := fs.Int("max-tokens", 128, "tokens per synthetic probe")
	minGain := fs.Float64("min-gain", 2.0, "minimum speedup percent required to adopt challenger")
	list := fs.Bool("list", false, "list saved tune.json profiles")
	reset := fs.Bool("reset", false, "clear all saved tune.json profiles")
	asJSON := fs.Bool("json", false, "print full JSON report")
	if fs.Parse(args) != nil {
		return 2
	}
	st := run.LoadTuneStore(dirs.Data())
	if *reset {
		if err := st.Reset(); err != nil {
			fmt.Fprintln(os.Stderr, "tune:", err)
			return 1
		}
		fmt.Println("Cleared tune.json.")
		return 0
	}
	if *list {
		entries := st.All()
		if *asJSON {
			return printJSON(entries)
		}
		if len(entries) == 0 {
			fmt.Println("No tuned profiles saved.")
			return 0
		}
		for _, e := range entries {
			status := "active"
			if e.LoadFailed {
				status = "load_failed"
			}
			extra := ""
			if e.Runner != "" {
				extra += fmt.Sprintf("  runner=%s", e.Runner)
			}
			if e.Threads > 0 {
				extra += fmt.Sprintf("  t=%d", e.Threads)
			}
			if e.MoECacheCPUShare != nil {
				extra += fmt.Sprintf("  moe_share=%.2f", *e.MoECacheCPUShare)
			}
			if e.SpecType != "" {
				extra += fmt.Sprintf("  spec=%s", e.SpecType)
				if e.SpecDraftNMax > 0 {
					extra += fmt.Sprintf("(n=%d)", e.SpecDraftNMax)
				}
			}
			if e.AltKV != "" {
				extra += fmt.Sprintf("  kv=%s", e.AltKV)
			}
			if e.AltDrafter != "" {
				extra += fmt.Sprintf("  drafter=%s", e.AltDrafter)
			}
			if e.AltKVResident != "" {
				extra += fmt.Sprintf("  kv_res=%s", e.AltKVResident)
			}
			fmt.Printf("%s  winner=%s (%s)  decode=%.1f tok/s (base %.1f, %+.1f%%)  prefill=%.1f tok/s  ub=%d split=%s%s\n",
				e.Key.String(), e.Winner, status, e.DecodeTokS, e.BaselineTokS, e.SpeedupPct, e.PrefillTokS, e.UBatch, e.SplitMode, extra)
		}
		return 0
	}
	var cards []int
	for _, s := range splitList(*cardsRaw) {
		n, err := strconv.Atoi(s)
		if err != nil || n < 0 {
			fmt.Fprintf(os.Stderr, "tune: invalid card index %q\n", s)
			return 2
		}
		cards = append(cards, n)
	}
	s, err := supervisor("", true)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer s.Shutdown()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	logf := func(format string, a ...any) {
		if !*asJSON {
			fmt.Fprintf(os.Stderr, format+"\n", a...)
		}
	}
	rep, err := s.Tune(ctx, run.TuneRequest{
		Model:        *model,
		Path:         *path,
		Backend:      *backend,
		BackendBin:   *backendBin,
		DraftPath:    *draftPath,
		SpecType:     *specType,
		Cards:        cards,
		Slots:        *slots,
		CtxPerSlot:   *ctxSize,
		KVType:       *kv,
		PromptTokens: *promptTokens,
		MaxTokens:    *maxTokens,
		MinGainPct:   *minGain,
		Logf:         logf,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "tune:", err)
		return 1
	}
	if *asJSON {
		return printJSON(rep)
	}
	fmt.Printf("tune key: %s\n", rep.Key.String())
	fmt.Printf("winner:   %s (%s)\n", rep.Winner, rep.Reason)
	fmt.Printf("result:   decode=%.1f tok/s (baseline %.1f tok/s, %+.2f%%) prefill=%.1f tok/s digest=%s\n",
		rep.Entry.DecodeTokS, rep.Entry.BaselineTokS, rep.SpeedupPct, rep.Entry.PrefillTokS, rep.Entry.ProbeDigest)
	for _, arm := range rep.Arms {
		if arm.Error != "" {
			fmt.Printf("  %-20s ERROR: %s\n", arm.Name, arm.Error)
			continue
		}
		fmt.Printf("  %-20s parity=%-5v decode=%6.1f tok/s prefill=%7.1f tok/s\n",
			arm.Name, arm.ParityOK, arm.DecodeTokS, arm.PrefillTokS)
	}
	return 0
}

func printAudit(a run.GPUPolicyAudit, asJSON bool) int {
	if asJSON {
		return printJSON(a)
	}
	if a.CPUName != "" || a.LogicalCores > 0 {
		fmt.Printf("cpu:      %s (logical=%d phys=%d l3_ccd=%d hybrid=%v) threads(full_gpu=%d, offload=%d) anti_lag=--poll 0 --prio 0\n",
			a.CPUName, a.LogicalCores, a.PhysicalCores, a.L3Cores, a.HybridCPU, a.FullGPUThreads, a.OffloadThreads)
	}
	fmt.Printf("topology: cards=%d cross_socket=%v nvlink=%v fingerprint=%s", a.Topology.CardCount, a.Topology.CrossSocket, a.Topology.AllNVLink, a.Topology.Fingerprint)
	if a.Topology.TotalPeakBWGbps > 0 {
		fmt.Printf(" total_bw=%.1f GB/s", a.Topology.TotalPeakBWGbps)
	}
	if a.Topology.MinPCIeBWGbps > 0 {
		fmt.Printf(" min_pcie=%.2f GB/s ratio=%.1fx", a.Topology.MinPCIeBWGbps, a.Topology.VRAMToPCIeRatio)
	}
	fmt.Println()
	for _, g := range a.GPUs {
		numa := "n/a"
		if g.NUMANode != nil {
			numa = fmt.Sprintf("%d", *g.NUMANode)
		}
		bwSrc := "table"
		if g.MemBusWidth > 0 && g.MaxMemClockMHz > 0 {
			bwSrc = fmt.Sprintf("%db@%dMHz", g.MemBusWidth, g.MaxMemClockMHz)
		}
		nvlinkInfo := ""
		if len(g.NVLinkPeers) > 0 {
			nvlinkInfo = fmt.Sprintf(" nvlink_peers=%v", g.NVLinkPeers)
		}
		fmt.Printf("  gpu[%d]: %s (%s, cc=%s, %d MiB) bw=%.1f GB/s (%s) pcie=Gen%dx%d(eff %.2f GB/s) numa=%s%s\n",
			g.Index, g.Name, g.Vendor, g.ComputeCap, g.VRAMTotalMiB, g.PeakBWGbps, bwSrc,
			probe.EffectivePCIeGen(g), probe.EffectivePCIeWidth(g), g.PCIeBWGbps, numa, nvlinkInfo)
		if g.Capabilities != nil {
			c := g.Capabilities
			fmt.Printf("          caps: fast_fp16=%v slow_fp16=%v dp4a=%v tensor_cores=%v cuda_graphs=%v pdl=%v\n",
				c.HasFastFP16, c.SlowFP16, c.HasDP4A, c.HasTensorCores, c.HasCUDAGraphs, c.HasPDL)
		}
	}
	fmt.Printf("policy: family=%s split(moe=%s, dense=%s) kv(non_mtp=%s) ubatch(512m=%d, 1.5g=%d, 4g=%d)\n",
		a.Family, a.MoESplitMode, a.DenseSplitMode, a.NonMTPKV, a.UBatchTight, a.UBatchMedium, a.UBatchRoomy)
	if a.LinkBudget != nil {
		lb := a.LinkBudget
		fmt.Printf("link:   vram=%.1f GB/s pcie=Gen%dx%d(%.2f GB/s) host_ram=%.1f GB/s cpu/pcie=%.2fx",
			lb.VRAMPeakBWGbps, lb.PCIeGen, lb.PCIeWidth, lb.PCIeBWGbps, lb.HostRAMBWGbps, lb.CPUOverPCIe)
		if a.MoECacheCPUShare != nil {
			fmt.Printf(" init_moe_cpu_share=%.2f", *a.MoECacheCPUShare)
		}
		fmt.Println()
	}
	if len(a.AccelEnv) > 0 {
		fmt.Printf("env:    %s\n", strings.Join(a.AccelEnv, " "))
	} else {
		fmt.Println("env:    (none)")
	}
	for _, n := range a.Notes {
		fmt.Printf("note:   %s\n", n)
	}
	return 0
}

func printJSON(v any) int {
	b, _ := json.MarshalIndent(v, "", "  ")
	fmt.Println(string(b))
	return 0
}

func supervisor(profile string, noAuto bool) (*run.Supervisor, error) {
	p, err := run.LoadProfile(profile)
	if err != nil {
		return nil, err
	}
	return run.New(run.Config{DataDir: dirs.Data(), Profile: p, Version: version, NoAutoStart: noAuto})
}

func cmdPlan(args []string) int {
	fs := newFlags("plan")
	profile := fs.String("profile", "", "game profile file")
	if fs.Parse(args) != nil {
		return 2
	}
	s, err := supervisor(*profile, true)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer s.Shutdown()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	p, err := s.Plan(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, "plan:", err)
		return 1
	}
	return printJSON(p)
}

func cmdInstall(args []string) int {
	fs := newFlags("install")
	model := fs.String("model", "", "model id from the plan")
	profile := fs.String("profile", "", "game profile file")
	backend := fs.String("backend", "", "backend id (default: automatic)")
	backendOnly := fs.Bool("backend-only", false, "install and select only the llama.cpp backend (no catalog model)")
	yes := fs.Bool("yes", false, "do not ask")
	if fs.Parse(args) != nil || (!*backendOnly && *model == "") {
		fmt.Fprintln(os.Stderr, "install needs --model ID (or --backend-only)")
		return 2
	}
	if tg, ok := app.Find(dirs.Data()); ok {
		return installViaReq(tg, *model, *backend, *backendOnly)
	}
	s, err := supervisor(*profile, true)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer s.Shutdown()
	if !*yes {
		what := *model
		if *backendOnly && what == "" {
			what = "model server backend"
		}
		fmt.Printf("Install %s into %s? [y/N] ", what, dirs.Data())
		var a string
		fmt.Scanln(&a)
		if !strings.HasPrefix(strings.ToLower(a), "y") {
			return 1
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	done := make(chan error, 1)
	if *backendOnly && *model == "" {
		go func() { done <- s.InstallBackendSync(ctx, *backend) }()
	} else {
		go func() { done <- s.InstallSync(ctx, *model, *backend) }()
	}
	return waitBar(s, done)
}

func installVia(tg app.Target, model, backend string) int {
	return installViaReq(tg, model, backend, false)
}

func installViaReq(tg app.Target, model, backend string, backendOnly bool) int {
	c := &http.Client{Timeout: 10 * time.Second}
	body, _ := json.Marshal(map[string]any{"model": model, "backend": backend, "backend_only": backendOnly})
	req, err := tg.NewRequest("POST", "/engine/v1/install", bytes.NewReader(body))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.Do(req)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 202 {
		fmt.Fprintf(os.Stderr, "install: %s %s\n", resp.Status, b)
		return 1
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	var result error
	err = follow(ctx, tg, "", func(st standing, _ *event.Event) bool {
		var ph struct{ Phase, Message string }
		if e, ok := st.get("phase"); ok {
			json.Unmarshal(e.Body, &ph)
		}
		bar := run.Status{Message: ph.Message}
		if e, ok := st.get("install.progress"); ok {
			var p run.Progress
			if json.Unmarshal(e.Body, &p) == nil {
				bar.Progress = &p
			}
		}
		fmt.Fprint(os.Stderr, "\r\033[K"+renderBar(bar))
		if _, running := st.get("job"); running || ph.Phase == "downloading" || ph.Phase == "installing" {
			return false
		}
		switch ph.Phase {
		case "error":
			result = fmt.Errorf("%s", ph.Message)
		case "stopping":
			result = fmt.Errorf("the engine is stopping")
		}
		return true
	})
	fmt.Fprint(os.Stderr, "\r\033[K")
	if err == errEngineEnded {
		err = fmt.Errorf("lost the engine: %v", err)
	}
	if err == nil {
		err = result
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "install failed:", err)
		return 1
	}
	fmt.Println("Installed.")
	return 0
}

// waitBar draws the install bar of an in-process install: it wakes on the supervisor's phase,
// job and install.progress words, redraws each time, and ends when the install returns.
func waitBar(s *run.Supervisor, done chan error) int {
	w, err := s.Hub().Wake("install.progress", "phase", "job")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer w.Close()
	for {
		select {
		case err := <-done:
			fmt.Fprint(os.Stderr, "\r\033[K")
			if err != nil {
				fmt.Fprintln(os.Stderr, "install failed:", err)
				return 1
			}
			fmt.Println("Installed.")
			return 0
		case <-w.C():
			fmt.Fprint(os.Stderr, "\r\033[K"+renderBar(s.Status()))
		}
	}
}

func renderBar(st run.Status) string {
	p := st.Progress
	if p == nil || p.TotalBytes <= 0 {
		return st.Message
	}
	const w = 30
	frac := float64(p.DoneBytes) / float64(p.TotalBytes)
	if frac > 1 {
		frac = 1
	}
	n := int(frac * w)
	return fmt.Sprintf("%-22s [%s%s] %3.0f%% %s/%s %s/s ETA %ds", trunc(p.Step, 22), strings.Repeat("#", n), strings.Repeat(".", w-n),
		frac*100, human(p.DoneBytes), human(p.TotalBytes), human(int64(p.RateBps)), p.ETAS)
}

func trunc(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

func human(b int64) string {
	f := float64(b)
	for _, u := range []string{"B", "KB", "MB", "GB"} {
		if f < 1024 {
			return fmt.Sprintf("%.1f%s", f, u)
		}
		f /= 1024
	}
	return fmt.Sprintf("%.1fTB", f)
}

// cmdImportBuild puts a llama-server built on this machine in place as a build (run.ImportBuild).
func cmdImportBuild(args []string) int {
	fs := newFlags("import-build")
	id := fs.String("id", "", "backend id, as the catalog names it (metal-mac-arm64 on Apple silicon)")
	tag := fs.String("tag", "", "llama.cpp release tag the source was built from (b12651)")
	if fs.Parse(args) != nil || fs.NArg() != 1 || *id == "" || *tag == "" {
		fmt.Fprintln(os.Stderr, "usage: easy-engine import-build --id ID --tag TAG PATH")
		return 2
	}
	s, err := supervisor("", true)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer s.Shutdown()
	a, err := s.ImportBuild(context.Background(), fs.Arg(0), *id, *tag)
	if err != nil {
		fmt.Fprintln(os.Stderr, "import-build:", err)
		return 1
	}
	fmt.Printf("Imported %s@%s (sha256 %s), selected.\n", a.ID, a.Tag, a.SHA256)
	return 0
}

func cmdImport(args []string) int {
	if len(args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: easy-engine import PATH")
		return 2
	}
	s, err := supervisor("", true)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer s.Shutdown()
	if err := s.ImportSync(context.Background(), args[0]); err != nil {
		fmt.Fprintln(os.Stderr, "import:", err)
		return 1
	}
	fmt.Println("Imported.")
	return 0
}

func engineTarget() (app.Target, bool) { return app.Find(dirs.Data()) }

// cmdToken prints the engine's bearer token (made if absent); --new replaces it; --list shows
// the paired clients' tokens (id, name, created; never a token); --revoke ID revokes one.
func cmdToken(args []string) int {
	fs := newFlags("token")
	fresh := fs.Bool("new", false, "replace the token with a new one (clients must be given the new one)")
	list := fs.Bool("list", false, "list the paired clients' tokens (id, name, created)")
	revoke := fs.String("revoke", "", "revoke a paired client's token by its id")
	if fs.Parse(args) != nil {
		return 2
	}
	st := tokens.Open(dirs.Data())
	switch {
	case *list && (*fresh || *revoke != ""), *fresh && *revoke != "":
		fmt.Fprintln(os.Stderr, "token: give one of --new, --list, --revoke")
		return 2
	case *list:
		return tokenList(st, os.Stdout)
	case *revoke != "":
		return tokenRevoke(st, *revoke, os.Stdout)
	}
	var tok string
	var err error
	if *fresh {
		tok, err = st.NewMaster()
	} else {
		tok, err = st.Master()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "token:", err)
		return 1
	}
	fmt.Println(tok)
	return 0
}

// cmdHealth prints GET /engine/v1/health short (--json: as it is).
func cmdHealth(args []string) int {
	fs := flag.NewFlagSet("health", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "print the whole answer as JSON")
	if fs.Parse(args) != nil {
		return 2
	}
	tg, ok := engineTarget()
	if !ok {
		fmt.Fprintln(os.Stderr, "easy-engine: no engine is running")
		return 1
	}
	req, _ := tg.NewRequest("GET", "/engine/v1/health", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer resp.Body.Close()
	if *asJSON || resp.StatusCode != 200 {
		io.Copy(os.Stdout, resp.Body)
		return 0
	}
	var h run.Health
	if err := json.NewDecoder(resp.Body).Decode(&h); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Printf("miss: reuse under %.2f with more than %d fresh tokens\n", h.Floor, h.Fresh)
	for _, l := range h.Lines() {
		fmt.Println(l)
	}
	return 0
}

// cmdShape says a mind's shape (easy-engine shape <mind>), or re-forms it
// (easy-engine shape <mind> <slots> <ctx per slot> [drain seconds]) and says how long it took.
func cmdShape(args []string) int {
	if len(args) != 1 && len(args) != 3 && len(args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: easy-engine shape <mind> [<slots> <tokens per slot> [<seconds to let calls land>]]")
		return 2
	}
	tg, ok := engineTarget()
	if !ok {
		fmt.Fprintln(os.Stderr, "easy-engine: no engine is running")
		return 1
	}
	if len(args) == 1 {
		req, _ := tg.NewRequest("GET", "/engine/v1/minds", nil)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		defer resp.Body.Close()
		var l struct{ Minds []run.Mind }
		if err := json.NewDecoder(resp.Body).Decode(&l); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		for _, m := range l.Minds {
			if m.Name != args[0] {
				continue
			}
			busy := 0
			for _, sl := range m.SlotsNow {
				if sl.Busy {
					busy++
				}
			}
			fmt.Printf("%s: %s, %d slots of %d tokens, %d busy, %d in the air, %d held\n", m.Name, m.Phase, m.Shape.Slots, m.Shape.CtxPerSlot, busy, m.InFlight, m.Held)
			if n := m.LastShape; n != nil {
				by := "asked"
				if n.Auto {
					by = "by itself"
				}
				back := ""
				if n.PutBack {
					back = ", put back"
				}
				fmt.Printf("last re-formed %s: %d x %d -> %d x %d %s%s, in %.1fs: %s\n", n.At.Format("15:04:05"), n.From[0], n.From[1], n.To[0], n.To[1], by, back, n.TookS, n.Why)
			}
			return 0
		}
		fmt.Fprintln(os.Stderr, "easy-engine: no mind of that name")
		return 1
	}
	var in run.ShapeAsk
	if _, err := fmt.Sscan(args[1]+" "+args[2], &in.Slots, &in.CtxPerSlot); err != nil {
		fmt.Fprintln(os.Stderr, "shape: <slots> <tokens per slot> are numbers")
		return 2
	}
	if len(args) == 4 {
		fmt.Sscan(args[3], &in.DrainS)
	}
	b, _ := json.Marshal(in)
	req, _ := tg.NewRequest("POST", "/engine/v1/minds/"+args[0]+"/shape", bytes.NewReader(b))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer resp.Body.Close()
	var r run.Reshaped
	raw, _ := io.ReadAll(resp.Body)
	if json.Unmarshal(raw, &r) != nil || r.Mind.Name == "" {
		fmt.Fprintf(os.Stderr, "shape: %s %s\n", resp.Status, raw)
		return 1
	}
	fmt.Printf("%s: %d x %d -> %d x %d, %s, in %.2fs (held %d, cut off %d, bound %.0fs)\n", r.Mind.Name, r.From[0], r.From[1], r.Mind.Shape.Slots, r.Mind.Shape.CtxPerSlot, r.Mind.Phase, r.TookS, r.Held, r.CutOff, r.DrainMax)
	for _, t := range r.Steps {
		fmt.Printf("  %-10s %6.2fs\n", t.Step, t.S)
	}
	if r.Why != "" {
		fmt.Println("  why:", r.Why)
	}
	fmt.Println("  kept:", r.Kept)
	if r.PutBack {
		return 1
	}
	return 0
}

func cmdStatus() int {
	tg, ok := engineTarget()
	if !ok {
		fmt.Println(`{"running": false}`)
		return 1
	}
	req, _ := tg.NewRequest("GET", "/engine/v1/status", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer resp.Body.Close()
	io.Copy(os.Stdout, resp.Body)
	return 0
}

func cmdStop() int {
	d, err := lifecycle.ReadLock(filepath.Join(dirs.Data(), "engine.lock"))
	tg, ok := engineTarget()
	if err != nil || !ok {
		fmt.Println("No engine is running.")
		return 0
	}
	// the engine's exit is the event: watched before the shutdown is asked, so it cannot be missed.
	// (lifecycle.PidStart and host.StartOf agree on linux, not on darwin or windows, so the lock's
	// start is checked with PidStart and the watch is host.Exits.)
	var ended <-chan struct{}
	if st, err := lifecycle.PidStart(d.Pid); err == nil && (d.Start == "" || st == d.Start) {
		if ch, release, err := host.Exits(d.Pid); err == nil {
			defer release()
			ended = ch
		}
	}
	req, _ := tg.NewRequest("POST", "/engine/v1/shutdown", nil)
	if resp, err := http.DefaultClient.Do(req); err == nil {
		resp.Body.Close()
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if ended == nil {
		// no process event here: the engine's own event stream ends when the engine does, and a
		// refused connection says it is already gone
		err := follow(ctx, tg, "", func(standing, *event.Event) bool { return false })
		var ue *url.Error
		if err == errEngineEnded || errors.As(err, &ue) {
			fmt.Println("Stopped.")
			return 0
		}
		fmt.Fprintln(os.Stderr, "engine did not stop:", err)
		return 1
	}
	select {
	case <-ended:
		fmt.Println("Stopped.")
		return 0
	case <-ctx.Done():
		fmt.Fprintln(os.Stderr, "interrupted before the engine stopped")
		return 1
	}
}

// cmdGPU prints the adapters, the processes holding memory on them and the reserve the engine
// plans around. With an engine running it asks that engine (which knows its own server's pid);
// otherwise it senses here.
func cmdGPU(args []string) int {
	fs := newFlags("gpu")
	profile := fs.String("profile", "", "game profile file")
	hostPID := fs.Int("host-pid", 0, "the host app's pid (default: the profile's)")
	asJSON := fs.Bool("json", false, "print JSON")
	if fs.Parse(args) != nil {
		return 2
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	var rep gpusense.GPUReport
	if tg, ok := engineTarget(); ok {
		if *hostPID > 0 {
			body := strings.NewReader(fmt.Sprintf(`{"pid": %d}`, *hostPID))
			req, _ := tg.NewRequest("POST", "/engine/v1/host", body)
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				return 1
			}
			resp.Body.Close()
			if resp.StatusCode != http.StatusNoContent {
				fmt.Fprintln(os.Stderr, "host:", resp.Status)
				return 1
			}
		}
		req, _ := tg.NewRequest("GET", "/engine/v1/gpu?refresh=1", nil)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 || json.NewDecoder(resp.Body).Decode(&rep) != nil {
			fmt.Fprintln(os.Stderr, "gpu: the engine did not answer with a report:", resp.Status)
			return 1
		}
	} else {
		s, err := supervisor(*profile, true)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		defer s.Shutdown()
		if *hostPID > 0 {
			if err := s.SetHost(run.HostSet{PID: *hostPID}); err != nil {
				fmt.Fprintln(os.Stderr, err)
				return 1
			}
		}
		if rep, err = s.GPUReport(ctx, true); err != nil {
			fmt.Fprintln(os.Stderr, "gpu:", err)
			return 1
		}
	}
	if *asJSON {
		return printJSON(rep)
	}
	fmt.Print(formatGPU(rep))
	return 0
}

func gb(mib int) string { return fmt.Sprintf("%.1f GB", float64(mib)/1024) }

func formatGPU(r gpusense.GPUReport) string {
	var b strings.Builder
	if len(r.Adapters) == 0 {
		b.WriteString("No graphics adapter found.\n")
	}
	for _, a := range r.Adapters {
		kind := "discrete"
		switch {
		case a.Unified:
			kind = "unified memory"
		case a.Integrated:
			kind = "integrated"
		}
		role := ""
		if a.Index == r.EngineAdapter {
			role += " [engine]"
		}
		if a.Index == r.HostAdapter {
			role += " [host]"
		}
		used := "used unknown"
		if a.UsedMiB >= 0 {
			used = fmt.Sprintf("%d MiB used", a.UsedMiB)
		}
		fmt.Fprintf(&b, "adapter %d: %s (%s, %s) %d MiB dedicated, %d MiB shared, %s%s\n", a.Index, a.Name, a.Vendor, kind, a.DedicatedMiB, a.SharedMiB, used, role)
	}
	if len(r.Processes) > 0 {
		b.WriteString("processes:\n")
	}
	for _, p := range r.Processes {
		tag := ""
		if p.Ours {
			tag = " (engine)"
		} else if p.Host {
			tag = " (host)"
		}
		name := p.Name
		if name == "" {
			name = "?"
		}
		fmt.Fprintf(&b, "  pid %d %s on adapter %d: %d MiB dedicated, %d MiB shared%s\n", p.PID, name, p.Adapter, p.DedicatedMiB, p.SharedMiB, tag)
	}
	if r.EngineAdapter < 0 {
		b.WriteString("engine: CPU (no usable adapter)\n")
	} else {
		x := r.Reserve
		fmt.Fprintf(&b, "reserve: others %d MiB (%s), host %d MiB (%s), margin %d MiB, of %d MiB\n", x.OthersMiB, x.OthersBasis, x.HostMiB, x.HostBasis, x.MarginMiB, x.TotalMiB)
		fmt.Fprintf(&b, "free for the model: %s (%d MiB)\n", gb(r.FreeForModelMiB), r.FreeForModelMiB)
	}
	if r.OthersNote != "" {
		b.WriteString(r.OthersNote + "\n")
	}
	var keys []string
	for k := range r.Sources {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if r.Sources[k] != "ok" {
			fmt.Fprintf(&b, "source %s: %s\n", k, r.Sources[k])
		}
	}
	return b.String()
}

// aliasList is the repeated --alias HOST:PORT=MIND.
type aliasList struct{ list []app.Alias }

func (l *aliasList) String() string { return fmt.Sprint(l.list) }
func (l *aliasList) Set(v string) error {
	hp, mind, ok := api.ParseAlias(v)
	if !ok {
		return fmt.Errorf("want HOST:PORT=MIND, got %q", v)
	}
	h, ps, err := net.SplitHostPort(hp)
	p, perr := strconv.Atoi(ps)
	if err != nil || perr != nil || p < 1 || p > 65535 {
		return fmt.Errorf("want HOST:PORT=MIND, got %q", v)
	}
	l.list = append(l.list, app.Alias{Host: h, Port: p, Mind: mind})
	return nil
}
