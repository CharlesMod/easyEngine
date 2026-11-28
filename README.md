# easyEngine

A local LLM engine for game mods that sets itself up in one click.

A mod ships one small program, `easy-engine`, and launches it when the game starts. The engine:

- **Sets itself up.** It reads the machine's GPU, video memory, RAM and disk, recommends a model that fits,
  and downloads it along with a pinned llama.cpp build. Downloads resume if interrupted and are checked
  against SHA256 hashes. Setup runs from a page in the browser, and the same API can drive a setup window
  inside the game.
- **Runs the model.** It starts the stock llama.cpp server as a child process. A context balancer picks the
  number of slots, the context per slot and how many experts to offload from the measured free video memory.
  It leaves room for the game, shrinks when the game needs memory and grows back when the game is idle.
- **Can run a mod's agent.** If the mod's profile names a Python wheel, the engine installs it in its own
  environment and runs it.
- **Stops with the game.** When the game exits or crashes, everything stops.

A mod can instead point at any OpenAI compatible endpoint, and the engine then only forwards requests to it.

Models in the catalog: Gemma 4 26B RP (16 GB and 12 GB cards), Gemma 4 E4B RP (8 GB cards), and stock
Gemma 4 E2B, a fallback for small machines that the mod warns about.

## Build and test

```bash
go vet ./... && go test ./...
./core-check.sh   # the sizing core in core/, its own module at Go 1.23
```

```bash
./build.sh
```

`build.sh` builds Linux, Windows and macOS binaries into `dist/<os>-<arch>/`. Tests need no
GPU and no network. They use a fake model server.

The sizing core (footprint, shape chooser, calibration book and GGUF header reader) is a nested Go
module, `github.com/CharlesMod/easyEngine/core`, that other programs can require by its tag
(`core/vX.Y.Z`). See section 13 of [the engine design](docs/ENGINE.md).

## Docs

- [Engine design](docs/ENGINE.md): the control API, the game profile, the command line and the
  context balancer.
- [Footprints](docs/FOOTPRINTS.md): what each catalog model costs on a card, as measured,
  and how the planner uses it.
- [Samplers](docs/SAMPLERS.md): the sampler settings each model is meant to use and how
  the proxy enforces them.

## Used by

- [RimWorldLLM](https://github.com/CharlesMod/RimWorldLLM), a RimWorld mod.

## License

MIT, copyright (c) 2026 Charleszard. See [LICENSE](LICENSE).
