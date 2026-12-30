// fakealt is a lightweight fake basalt / tempest OpenAI-compatible server for unit tests.
// It speaks the exact basalt/tempest CLI conventions (`serve MODEL.basalt --host H --port P ...`,
// `--help`, `serve --help`, `--kv-resident`, `--kv-disk`, `--conversation-cache-disk-mib`,
// `--health-loading 503`) and serves `/health`, `/v1/models`, and `/v1/chat/completions`.
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
)

func mainHelp() string {
	kvDiskLine := "  --kv-disk auto|DIR           disk-backed KV streaming tier\n"
	if os.Getenv("FAKEALT_STRICT_KVDISK") != "" {
		kvDiskLine = "  --kv-disk DIR                disk-backed KV streaming (requires --kv int8 or --kv fp16, explicit --kv-resident N)\n"
	}
	return "fakealt serve MODEL.basalt [server args...]\n" +
		"  --model FILE                 the .basalt model file\n" +
		"  --max-context N              KV/state capacity (default 8192)\n" +
		"  --max-running N              max concurrent requests (default 1)\n" +
		"  --gpu A,B,..|all             GPUs to use\n" +
		"  --kv fp16|int8|nvfp4|fp8     KV storage format\n" +
		"  --drafter NAME               block/MTP drafter: dmtp, dflash2, or mtp\n" +
		"  --kv-resident N|host|auto    KV streaming resident window or auto\n" +
		kvDiskLine +
		"  --conversation-cache-disk-mib N  disk budget for parked conversations\n" +
		"  --conversation-cache-dir DIR     disk tier folder\n" +
		"  --conversation-cache-eviction NAME  lru or value\n"
}

func serveHelp() string {
	return "usage: fakealt serve [--model MODEL] [--alias ALIAS] [--host HOST] [--port PORT]\n" +
		"  --host HOST                  address to listen on\n" +
		"  --port PORT                  TCP port to listen on\n" +
		"  --alias ALIAS                model alias reported by API\n" +
		"  --max-running N              max concurrent requests\n" +
		"  --gpu GPU                    GPU selection\n" +
		"  --health-loading {200,503}   status code while loading\n"
}

func main() {
	args := os.Args[1:]
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h") {
		fmt.Print(mainHelp())
		return
	}
	if len(args) >= 2 && args[0] == "serve" && (args[1] == "--help" || args[1] == "-h") {
		fmt.Print(serveHelp())
		return
	}
	if len(args) > 0 && args[0] == "--version" {
		fmt.Println("fakealt 0.12.0")
		return
	}

	host := "127.0.0.1"
	port := "8080"
	alias := "basalt-model"
	health503 := false
	model := ""
	start := 0
	if len(args) > 0 && args[0] == "serve" {
		start = 1
		if len(args) > 1 && !strings.HasPrefix(args[1], "-") {
			model = args[1]
			start = 2
		}
	}
	for i := start; i < len(args); i++ {
		if i+1 < len(args) && strings.HasPrefix(args[i], "-") {
			switch args[i] {
			case "--model":
				model = args[i+1]
			case "--host":
				host = args[i+1]
			case "--port":
				port = args[i+1]
			case "--alias":
				alias = args[i+1]
			case "--health-loading":
				health503 = args[i+1] == "503"
			}
			i++
		}
	}
	if model == "" {
		fmt.Fprintln(os.Stderr, "error: missing .basalt model")
		os.Exit(2)
	}
	if _, err := os.Stat(model); err != nil {
		fmt.Fprintf(os.Stderr, "error: model %s not found: %v\n", model, err)
		os.Exit(2)
	}
	joinedArgs := " " + strings.Join(args, " ") + " "
	// Optional fault injection for autotuning tests (e.g. FAKEALT_REJECT_ARGS="--kv fp16|--kv-resident auto").
	if rej := strings.TrimSpace(os.Getenv("FAKEALT_REJECT_ARGS")); rej != "" {
		for _, pat := range strings.Split(rej, "|") {
			pat = strings.TrimSpace(pat)
			if pat != "" && strings.Contains(joinedArgs, " "+pat+" ") {
				fmt.Fprintf(os.Stderr, "error: %s is not supported by this model\n", pat)
				os.Exit(2)
			}
		}
	}
	fastArg := strings.TrimSpace(os.Getenv("FAKEALT_FAST_ARG"))
	isFast := fastArg != "" && strings.Contains(joinedArgs, " "+fastArg+" ")
	if ctl := os.Getenv("FAKEALT_CTL"); ctl != "" {
		rec := map[string]any{
			"args":                 args,
			"model":                model,
			"ld_library_path":      os.Getenv("LD_LIBRARY_PATH"),
			"cuda_visible_devices": os.Getenv("CUDA_VISIBLE_DEVICES"),
			"hip_visible_devices":  os.Getenv("HIP_VISIBLE_DEVICES"),
			"rocr_visible_devices": os.Getenv("ROCR_VISIBLE_DEVICES"),
		}
		if b, err := json.Marshal(rec); err == nil {
			_ = os.WriteFile(filepath.Join(ctl, "launch.json"), b, 0o644)
		}
	}

	ln, err := net.Listen("tcp", net.JoinHostPort(host, port))
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: port %s is in use: %v\n", port, err)
		os.Exit(2)
	}

	var healthCalls atomic.Int32
	loadingOnce := os.Getenv("FAKEALT_LOADING_ONCE") != ""

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		n := healthCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		if loadingOnce && n == 1 {
			if health503 {
				w.WriteHeader(http.StatusServiceUnavailable)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"status": "ok", "loaded": false, "loading": true, "service": "basalt", "percent": 50,
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status": "ok", "loaded": true, "loading": false, "service": "basalt", "model": alias,
		})
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"object": "list",
			"data":   []map[string]any{{"id": alias, "object": "model"}},
		})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		var req struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(raw, &req)
		replyText := "alt-ok:" + alias
		if len(req.Messages) > 0 {
			replyText += ":" + req.Messages[len(req.Messages)-1].Content
		}
		promptN := 128
		if len(req.Messages) > 0 {
			promptN = max(8, len(req.Messages[len(req.Messages)-1].Content)/4)
		}
		promptMs := 40.0
		predMs := 200.0
		if isFast {
			promptMs = 20.0
			predMs = 120.0
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-fakealt",
			"object": "chat.completion",
			"model":  alias,
			"choices": []map[string]any{{
				"index":         0,
				"message":       map[string]any{"role": "assistant", "content": replyText},
				"finish_reason": "stop",
			}},
			"usage":   map[string]any{"prompt_tokens": promptN, "completion_tokens": 32, "total_tokens": promptN + 32},
			"timings": map[string]any{"prompt_n": promptN, "prompt_ms": promptMs, "predicted_n": 32, "predicted_ms": predMs},
		})
	})

	srv := &http.Server{Handler: mux}
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		_ = srv.Close()
	}()

	fmt.Printf("[server] ready  http://%s:%s/v1  openai+anthropic\n", host, port)
	if !loadingOnce {
		fmt.Printf("[server] loaded %s\n", alias)
	}
	if err := srv.Serve(ln); err != nil && err != http.ErrServerClosed {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
