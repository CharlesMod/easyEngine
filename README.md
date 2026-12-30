# easyEngine

A self-configuring, hardware-aware local LLM runtime built as a single native Go binary (`easy-engine`) for game mods and multi-mind local fleets.

A mod or host app ships `easy-engine` and starts it alongside the application. With no manual flags, Docker containers, or Python setup required from the end user, `easy-engine` probes the machine, tunes the inference backend for the exact GPU/CPU/PCIe topology, manages VRAM alongside games, and exposes an OpenAI-compatible API.

## Highlights

- **One-click hardware setup & auditing (`easy-engine setup` / `audit` / `plan`)** — Probes GPU architecture, VRAM bandwidth, PCIe gen/width, NUMA, hybrid CPU cores, system RAM, and disk; recommends a model that fits; downloads models and pinned `llama.cpp` builds with HTTP Range resume and SHA256 verification. Serves both a built-in browser setup UI and an HTTP API for in-game setup panels.
- **Multi-backend inference (`llama.cpp` + optional `basalt` & `tempest`)** — Uses `llama-server` as the universal default (GGUF models, LoRA adapters, multi-slot KV parking, Pascal through Blackwell, Apple Silicon, CPU) and adds an optional capability-gated backend rung for **[Basalt](https://github.com/jesdga95/basalt)** (NVIDIA Blackwell `sm_120+`, automatic CUDA 13 SONAME discovery) and **[Tempest](https://github.com/rimuwu1/tempest)** (AMD RDNA 2–4 `gfx103x`–`gfx120x`) on `.basalt` packs, falling back cleanly to `llama.cpp` with an explicit reason whenever GGUF- or `llama.cpp`-only features are requested.
- **First-class speculative decoding (`DFlash2` / `DFlash` / `MTP` / `ngram-mod`)** — Reads drafter GGUF headers (including DFlash2 block-diffusion metadata), sizes drafter weights, SWA KV cache, and verify buffers in VRAM, pairs catalog drafters automatically, and validates `--spec-type` / `--spec-draft-model` support against the installed server binary.
- **Empirical hardware autotuner (`easy-engine tune`)** — Runs A/B–B/A seed-reversed tournaments scoring combined prefill + decode wall time across micro-batch size (`-ub`), offload threads (`-t`), `--layered-prefill`, dynamic GPU MoE expert cache (`--moe-cache-mib`), PCIe/RAM link-budget `--moe-cache-cpu-share`, speculative drafters (`none` vs `ngram-mod` vs `draft-mtp` / `draft-dflash2` + `--spec-draft-n-max`, with automatic drafter VRAM headroom trimming), and `basalt`/`tempest` `--kv` / `--drafter` / `--kv-resident`. Winners persist in `tune.json` + `state.json` per `(topology, backend, model)` and auto-apply on launch.
- **Game-aware VRAM balancing & bounded LRU KV tiering** — Picks slots, context per slot, and CPU-offloaded MoE experts from live free VRAM. Before shrinking context or yielding to a game (`--yield-to-games`), idle `X-Context-Key` sessions are pre-parked to a path-confined, bounded LRU disk cache (`slot_cache_max_mib` / `slot_cache_max_files`) and restored automatically when VRAM returns.
- **Agent host & external endpoint passthrough** — Optionally installs and supervises a mod's Python agent in an isolated `uv` environment, enforces per-model sampler policies, or forwards transparently to any external OpenAI-compatible endpoint. Starts and stops cleanly with the parent application.

## Measured Performance (`>13k`-Token Coding Workload)

Representative apples-to-apples benchmark on a single consumer **NVIDIA RTX 5080 (16 GB, Blackwell `sm_120`, PCIe Gen5×16)** running **`Qwen4-35B-A3B-Unbound`** (65k ctx, `temperature=0`, `seed=42`, `512` generated tokens per turn, ~11 GiB free VRAM while resident voice models held ~3.5 GiB):

| Configuration (`RTX 5080 16 GB`, `13,372 → 13,971` tok) | Cold Prefill (`13.4k` tok) | Cold Decode (`512` tok @ `13.4k` ctx) | Warm Decode (`512` tok @ `14.0k` ctx) | Warm Turn Wall (`512` tok) | Draft Accept |
|---|---:|---:|---:|---:|---:|
| `llama.cpp` baseline (`--moe-cache-mib 5120`, `cpu-share=0.25`, no draft) | `519.4 tok/s` (`25.8s`) | `42.1 tok/s` | `47.3 tok/s` | `11.90s` | — |
| `llama.cpp` + link-budget autotuned `--moe-cache-cpu-share 0.75` | **`1,048.9 tok/s`** (`12.8s`) | **`54.8 tok/s`** | **`55.4 tok/s`** | `10.07s` | — |
| **`basalt v0.12.0` backend (`NVFP4` + Desk/Shelf + `dmtp`, `--kv nvfp4`)** | **`3,362.5 tok/s`** (`4.0s`*) | **`140.7 tok/s`** | **`170.8 tok/s`** (peak `186.1`) | **`3.46s`** | **`56.1% / 67.5%`** (`dl=3.3`) |

*\*`basalt` lazy-loads weights once on first request, then prefilled `13,372` tokens in `4.0s` (`4.1s` TTFT); Turn 2 warm-KV TTFT was `0.5s`, using `9.0 GiB` model VRAM + `0.1 GiB` elastic NVFP4 KV (`89.4%` hot-expert cache hit, `0.0%` PCIe thrash).*

**TL;DR:**
- Adding the optional **`basalt`** backend delivers **~+200% faster (`~3.0×`)** prefill and warm decode over already-tuned `llama.cpp` — and **~+261% decode (`3.6×`) / +547% prefill (`6.5×`)** (~**4× end-to-end**) over the baseline on Blackwell (`sm_120+`) at 14k context.
- On `llama.cpp` partial-offload MoEs (all GPU families), **link-budget `--moe-cache-cpu-share` tuning** alone delivers **+102% prefill (`2.0×`)** and **+17–30% decode**, while the autotuner's no-spec baseline prevents speculative-verify regressions on CPU-offloaded experts.

## Quick CLI Reference

```bash
easy-engine audit                         # inspect GPU/PCIe/RAM topology, link budget & initial moe-cache cpu-share
easy-engine plan  [--profile F]           # show recommended model, backend & memory shape
easy-engine tune  [--backend auto|llama|basalt|tempest] [--path MODEL] [--draft DRAFTER] [--prompt-tokens 256]
easy-engine tune  -list                   # list saved tuned profiles in tune.json
easy-engine setup [--profile F]           # open browser setup UI
easy-engine serve --profile F --parent-pid P [--yield-to-games]
easy-engine health --json                 # inspect per-mind KV cache hits, reuse & misses
```

## Built-in Catalog Models

- **Gemma 4 26B RP** (16 GB and 12 GB cards)
- **Gemma 4 E4B RP** (8 GB cards)
- **Gemma 4 E2B** (fallback for small machines, surfaced with a warning)

Custom GGUF models, drafters (`--spec-draft-model`), vision projectors (`--mmproj`), LoRA adapters, and `.basalt` packs can also be imported or launched directly.

## Build and Test

```bash
go vet ./... && go test ./...
./core-check.sh   # sizing core in core/, its own Go 1.23 module (linux/windows/darwin)
```

```bash
./build.sh
```

`build.sh` cross-compiles static (`CGO_ENABLED=0`) Linux, Windows, and macOS binaries into `dist/<os>-<arch>/`. Unit and integration tests need no GPU and no network — they exercise fake `llama-server` and `basalt`/`tempest` servers (`internal/fakellama`, `internal/fakealt`).

The sizing core (footprint estimator, shape chooser, calibration book, and GGUF header reader) lives in a nested Go module, `github.com/CharlesMod/easyEngine/core`, importable by tag (`core/vX.Y.Z`). See §13 of [docs/ENGINE.md](docs/ENGINE.md).

## Documentation

- [Engine design](docs/ENGINE.md): control API, game profile, CLI, context balancer, KV tiering, `basalt`/`tempest` backend rung, and `easy-engine tune` (§7q).
- [Footprints](docs/FOOTPRINTS.md): measured per-model VRAM/RAM costs and planner equations.
- [Samplers](docs/SAMPLERS.md): per-model sampler defaults and proxy enforcement.
- [Events](docs/EVENTS.md): live status and lifecycle event streams.
- [Streaming](docs/STREAMING.md): SSE streaming and proxy behavior.
- [llama.cpp builds](docs/LLAMA-BUILD.md): patched release ladder and CUDA/ROCm/Vulkan/Metal packaging.

## Used By

- [RimWorldLLM](https://github.com/CharlesMod/RimWorldLLM) — local LLM mod for RimWorld.
- **HiveOS** — multi-frame local LLM orchestration and agent fleet.

## License

MIT, copyright (c) 2026 Charleszard. See [LICENSE](LICENSE).
