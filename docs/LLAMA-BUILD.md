# The Hive's llama.cpp build

easyEngine runs a patched llama.cpp: upstream ggml-org/llama.cpp with the Hive's "easy" patch set on
top, built and published from the fork CharlesMod/llama.cpp as releases named `bNNNNN-easyK`
(upstream build NNNNN; K counts our releases over all builds, so b13005 after b12651-easy3 is b13005-easy4). The catalogue pins one such release as its first rung
and upstream's stock build of the same number as its second (ENGINE.md §3, "Which llama.cpp build").

This page says how that build is kept current and how to mend it. Its owner is the llama keeper
(`.claude/agents/llama-keeper.md`, which any session can summon). The keeper's worklog is
`~/.local/share/llama-keeper/WORKLOG.md` on the keeper's machine.

## Where things are

| What | Where |
|---|---|
| The fork | github.com/CharlesMod/llama.cpp |
| A patch set on an upstream tag | branch `easy/<tag>`: upstream `<tag>` plus the patches, nothing else |
| Releases | tags `bNNNNN-easyK`; each has every backend archive, `SHA256SUMS` and `easy-patches-<release>.tar.gz` |
| The workflow | branch `easy/ci`: `.github/workflows/easy-follow.yml` and the scripts in `.github/easy/` |
| The pin in easyEngine | `catalog/catalog.json` (made by `tools/gencatalog`) and `api/media.go` `mediaAuditTag` |
| A move of the pin | one rolling PR in easyEngine, from branch `llama/follow` |
| Agents' backups | branches `backup/<task>` on the fork |

## The patch set

As released in `b13005-easy4` (upstream b13005, branch `easy/b13005`; the first release easy-follow
made, 2026-12-07), nine source patches:

1. one CUDA buffer is at most 256 MiB (`GGML_CUDA_MAX_BUFFER_MIB`), against VRAM fragmentation
2. CUDA device buffers laid by the driver's VMM (`GGML_CUDA_VMM_BUFFERS=0` turns it off); prints `easy: CUDA VMM buffers on|off`
3. the server prints `easy: slot N released, idle`
4. Gemma 4 tool calls: string enums and typed values held to the schema
5. a view never starts a new buffer (cuda-chunk-views; upstream now has half of it)
6. sm_61: K-quant MMQ scale multiply in fp32
7. to 9. sm_61: flash attention as cuBLAS products for prompt batches (D 512), its scratch, and a rework

Left out since b12651-easy3: the Pascal IQ1/IQ2/IQ3 mat-vec patch. It conflicts with upstream's new
`MMVQ_PARAMETERS_PASCAL_DP4A` table (the conflict is saved in the keeper's notes as
`iq-pascal-conflict-b13005.diff`); a re-port needs `test-backend-ops` on a free P40, and no live mind
uses IQ1 to IQ3. easy1 to easy3 also carried CI commits (a trimmed `release.yml`); every build now
comes from `easy/ci` instead. The table in each release's notes is the authority for that release.

## How easy-follow keeps it current

It runs hourly (GitHub runs a schedule only from a repository's default branch, so the schedule is
live once `easy/ci` is the fork's default branch), by hand (`workflow_dispatch`, a dry run unless told
otherwise), and on a push to `easy/ci` (a check of the plan: ours carried onto its own base, never a
build). Real runs go one at a time; dry runs and push runs never wait for them.

1. **Plan.** Ours is the newest `bN-easyK` release on the fork. The target is upstream's Latest release,
   taken as the `bNNNNN` build at its commit (v1.1.1 is b12977); with `vars.EASY_TRACK=build`, upstream's
   newest build; or the `upstream_tag` given by hand. When the target is not newer than ours there is
   nothing to do; the schedule also waits while an open issue names the target. The patch set comes
   from `patches_from` when given, else from branch `easy/<target>` when it exists (a set carried by
   hand), else from ours. Commits that touch only `.github/` are left out. Each patch is cherry picked
   onto the target in order, its committer kept (so a set carried onto its own base keeps its shas).
   A patch that conflicts, or comes out empty because upstream took it, stops the run: the issue
   `[easy-follow] <tag>: patch does not apply` names the patch, the files and the conflict. Nothing
   is ever dropped quietly, and nothing is pushed.
2. **Build**, with the recipe of b12651-easy3's release.yml:

   | Job | Asset | Catalogue id |
   |---|---|---|
   | linux-cpu (ubuntu-22.04) | `llama-<rel>-bin-ubuntu-x64.tar.gz` | cpu-linux-x64 |
   | linux-vulkan (ubuntu-22.04) | `llama-<rel>-bin-ubuntu-vulkan-x64.tar.gz` | vulkan-linux-x64 |
   | linux-cuda (CUDA 12.8 container) | `llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz` and `cudart-llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz` | cuda-linux-x64, cudart-linux-x64 |
   | mac-arm64 (macos-26, Metal embedded) | `llama-<rel>-bin-macos-arm64.tar.gz` | metal-mac-arm64 |
   | mac-x64 (macos-15-intel, no Metal) | `llama-<rel>-bin-macos-x64.tar.gz` | cpu-mac-x64 |
   | win-cpu (windows-2025-vs2026) | `llama-<rel>-bin-win-cpu-x64.zip` | cpu-win-x64 |
   | win-vulkan | `llama-<rel>-bin-win-vulkan-x64.zip` | vulkan-win-x64 |
   | win-cuda12 (CUDA 12.4) | `llama-<rel>-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` | cuda-win-x64, cudart-win-x64 |
   | win-cuda13 (CUDA 13.5, about 3 h) | `llama-<rel>-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` | cuda13-win-x64, cudart13-win-x64 |

   Linux CUDA is native for the Hive's cards: P100/P40 (`60-real;61-real`), GTX 1650 Ti (`75-real`),
   RTX 3050 (`86-real`), RTX 5080 (`120a-real`), with the rest of upstream's CUDA 12 set as before.
   Windows CUDA keeps upstream's default sets. The arm64 ids come from upstream's stock rung.
3. **Smoke test** every archive on its runner: unpack it, `llama-server --version`, `--list-devices`,
   load a 1 MB model (ggml-org `tinyllamas/stories260K.gguf`, sha256 checked) on the CPU
   (`--device none -ngl 0`), ask one completion, and look for the `easy:` lines. The Windows zips are
   tested after llama-server is put into each, as shipped. The Linux CUDA archive runs with the CUDA
   toolkit's driver stub, so the CUDA backend loads. No runner has a GPU: the GPU check is Poe's (below).
4. **Release.** The assets must be exactly the set the catalogue reads. Then `SHA256SUMS`, the tag
   `<target>-easyK` (K one above every `easy` release and tag on the fork), a push of the tag and of
   `easy/<target>` (unless that branch exists; the token is needed only for a push), the release, and a check that GitHub's per asset digests (which gencatalog pins) equal
   `SHA256SUMS`. It never publishes over an existing release and never moves a tag. A tag left without
   its release, at the same commit, is finished on the next run.
5. **easyEngine PR.** `go run ./tools/gencatalog -out catalog/catalog.json -version <current> -repo CharlesMod/llama.cpp -llama-tag <release> -uv-tag <current>`
   (the stock rung follows the pin's build number), then `go test ./catalog/... ./tools/gencatalog/...`,
   then a commit on `llama/follow` and one rolling PR. `TestMediaAuditMatchesPin` fails on that PR by
   design until the media audit (ENGINE.md 7h) is redone for the new build and `mediaAuditTag` moves.
   The PR lists what is left to a person: the Poe check, the media audit, the ENGINE.md lines naming
   the pin, and the owned flags against the new `llama-server --help`.

A failure in steps 2 to 5 of a real run opens (or comments on) `[easy-follow] <tag>: build failed`.

## Settings on the fork

| Setting | Meaning |
|---|---|
| secret `EASY_KEEPER_TOKEN` | fine grained token, resource owner CharlesMod, repositories llama.cpp and easyEngine: Contents, Workflows, Pull requests and Issues read and write. Workflows because pushing upstream history carries workflow files. The schedule needs it, a real run needs it to push a tag or branch, and the easyEngine PR is opened only with it. Dry runs and pin checks do not. |
| default branch `easy/ci` | turns the hourly schedule on |
| `vars.EASY_FOLLOW` = `off` | stops the schedule, nothing else changed |
| `vars.EASY_TRACK` | `release` (default) or `build` (every upstream build, ten or more a day) |
| `vars.EASY_ISSUE_REPO` | where issues go (default: the fork; a fork starts with issues off) |
| `vars.EASY_ENGINE_REPO` | default `CharlesMod/easyEngine` |

## Recipes

### See what a run would do

```bash
gh workflow run easy-follow.yml -R CharlesMod/llama.cpp --ref easy/ci -f upstream_tag=b12977 -f dry_run=true
```

Add `-f targets=linux-cpu,linux-cuda` for a quick one, or `-f patches_from=<ref>` to try another set.
A dry run plans, builds, smoke tests and writes the release notes into the run's summary. It pushes,
tags, publishes and opens nothing.

To see what moving easyEngine's pin to an existing release would do (the regenerated catalogue, its
tests, the PR text), without committing anything:

```bash
gh workflow run easy-follow.yml -R CharlesMod/llama.cpp --ref easy/ci -f pin_check=b12651-easy3
```

### A patch no longer applies

The issue names the patch, the release it came from and the target. Carry the set onto the target by hand:

```bash
git clone --filter=blob:none https://github.com/CharlesMod/llama.cpp llama.cpp && cd llama.cpp
git fetch --no-tags https://github.com/ggml-org/llama.cpp tag <target>
git switch -c easy/<target> <target>
git log --reverse --format='%h %s' <base>..<ours>       # the set; skip the commits that touch only .github/
git cherry-pick <each patch, in order>                  # resolve, then git cherry-pick --continue
```

When the conflict touched CUDA code, build and check it on Poe first (below). Push `easy/<target>`,
dry run (it uses `easy/<target>` by itself), then run for real (`-f dry_run=false`) or let the
schedule pick it up, and close the issue. When upstream took the patch, leave it out and say so in
the issue.

### Add or drop a patch

Make the new set as a branch on the same base as ours, then release it:

```bash
git switch -c easy/<base>-<topic> <ours>          # e.g. easy/b12977-iq-pascal from b12977-easy1
# add: one patch, one commit, its message says what and why
# drop: git rebase --onto <commit>^ <commit>
git push origin easy/<base>-<topic>
gh workflow run easy-follow.yml -R CharlesMod/llama.cpp --ref easy/ci -f upstream_tag=<base> -f patches_from=easy/<base>-<topic> -f dry_run=true
gh workflow run easy-follow.yml -R CharlesMod/llama.cpp --ref easy/ci -f upstream_tag=<base> -f patches_from=easy/<base>-<topic> -f dry_run=false
```

The real run publishes `<base>-easy<K>` (the next K), which is then ours: the next run carries it forward.

### Cut a release by hand

Run the workflow for real, as above (`-f dry_run=false`, with `upstream_tag` and, if needed,
`patches_from`). It needs `EASY_KEEPER_TOKEN` to push the tag and branch; without it, push them by hand
at the commit the dry run planned (`git push origin <head>:refs/heads/easy/<target>`, then an annotated
tag `<release>` at `<head>`), and the real run finishes the release on them. A build made outside the workflow (on Poe, never on
sprinter) is no release: import it into a frame (next recipe), and the catalogue does not move.

### Roll a frame's engine forward or back

A frame keeps its builds in `<data>/backends/<id>@<tag>/` (`<data>` is `EASY_ENGINE_HOME`, else
`~/.local/share/easy-engine` on Linux) and names the one it runs in `<data>/state.json` (`backend`,
`build`). `GET /engine/v1/status` says which: `build.tag` is the build in use, `build.pin` the
catalogue's, `build.next` a move under way. The `start:` line in `logs/engine.log` names the binary.

**Forward with the catalogue** (the usual way): give the frame an easy-engine whose catalogue pins the
new release (the merged pin PR). At its next start or model load it fetches the pin in the background
(sha256 checked) and stages it; the next load smoke tests and runs it. A failed smoke test leaves it on
the old build and says so in `errors[]`. Once the new build serves, the old folder is removed.

**To a release the catalogue does not pin** (forward to a release under test, or back to an older
one), import it. Stop the frame's engine first: a running engine writes its own state over the import,
and import-build does not check for it (on Poe, `systemctl --user stop hive03-engine`, home
`~/hive03/share/engine/home/easy-engine`, only with the keeper's word). Then, in a folder of its own:

```bash
gh release download <rel> -R CharlesMod/llama.cpp -p 'llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz' -p 'cudart-llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz' -p SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz
tar -xzf cudart-llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz --strip-components=1 -C llama-<rel>
EASY_ENGINE_HOME=<the frame's home> easy-engine import-build --id cuda-linux-x64 --tag <rel> llama-<rel>
```

(Other frames take their own asset and id: `metal-mac-arm64` from the macos-arm64 tarball, the Windows
zips for `cuda-win-x64` and so on.) The import is smoke tested, selected and marked `.imported`. Start
the engine and check `build.tag` and the `start:` line. A build swap starts with a cold prompt cache.

**Back to following the catalogue**: an imported build ignores every new pin while it is selected.
Remove its marker, `rm <data>/backends/<id>@<tag>/.imported`, and the next start or load fetches and
stages the pin; or `easy-engine install --model <model id> --backend <id>` installs the pin and selects
it at once.

**Back to an older build**: no command selects a kept build, and once a new build serves only it, the
selected build and a staged one are kept. Going back means importing the older release again, as
above (an existing folder of that tag with another sha is replaced).

### Check a new build on Poe before the pin moves

The runners have no GPU, so a P40 check comes before a pin move is merged. On Poe, in a folder of
its own: download the release's `llama-<rel>-bin-ubuntu-cuda-12.8-x64.tar.gz` and the cudart
tarball, check them against `SHA256SUMS`, unpack both into one folder, and run llama-server there on
a free card with a real model (or import it into a second engine home, never the live
`hive03-engine`). Look for `easy: CUDA VMM buffers on` and `easy: slot N released, idle`, and one
reply. The old check script is `~/.local/share/ee-llama/scripts/poe-server-check.sh`.
