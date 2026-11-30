package gpusense

import (
	"context"
	"regexp"
	"strconv"

	"github.com/CharlesMod/easyEngine/probe"
)

var (
	creatorRE = regexp.MustCompile(`"IOUserClientCreator"\s*=\s*"pid (\d+), ([^"]*)"`)
	inUseRE   = regexp.MustCompile(`"In use system memory"\s*=\s*(\d+)`)
)

// DarwinClients lists the processes that hold a GPU user client open (pid -> name), from the
// IOUserClientCreator of each client in ioreg. Both class names are read: AGXDeviceUserClient
// (Apple silicon) and IOGPUDeviceUserClient (newer macOS).
func DarwinClients(ctx context.Context, s probe.Sources) map[int]string {
	out := map[int]string{}
	for _, class := range []string{"AGXDeviceUserClient", "IOGPUDeviceUserClient"} {
		b, err := s.Run(ctx, "ioreg", "-r", "-c", class, "-w0")
		if err != nil {
			continue
		}
		for _, m := range creatorRE.FindAllStringSubmatch(string(b), -1) {
			if pid, err := strconv.Atoi(m[1]); err == nil {
				out[pid] = baseName(m[2])
			}
		}
	}
	return out
}

// darwinProcs is what macOS gives without root, where memory is unified and no per-process GPU
// figure exists. One row per GPU client pid with 0 MiB (a newcomer is seen as an opener), plus
// one row, PID -1 named "others on the GPU", holding the whole GPU's "In use system memory"
// (IOAccelerator PerformanceStatistics, read in bytes, kept in whole MiB: 1 MiB resolution, well under the 128 MiB Floor).
// The engine's own share is not known per process either: the tracker's baseline, taken at the
// first reading after the engine's model is loaded, absorbs it, so growth of row -1 beyond the
// Floor is another application's use. Adapter 0 (the one Apple GPU). It is read on the existing
// 1 s level; no new clock.
func darwinProcs(ctx context.Context, s probe.Sources, as []Adapter, src map[string]string) []Process {
	idx := 0
	if len(as) > 0 {
		idx = as[0].Index
	}
	var out []Process
	clients := DarwinClients(ctx, s)
	if len(clients) == 0 {
		src["ioreg-clients"] = "no GPU clients read"
	} else {
		src["ioreg-clients"] = "ok"
	}
	for pid, name := range clients {
		out = append(out, Process{PID: pid, Name: name, Adapter: idx})
	}
	b, err := s.Run(ctx, "ioreg", "-r", "-c", "IOAccelerator", "-w0")
	src["ioreg-memory"] = srcStatus(err)
	if err == nil {
		if m := inUseRE.FindSubmatch(b); m != nil {
			if n, err := strconv.ParseInt(string(m[1]), 10, 64); err == nil {
				out = append(out, Process{PID: -1, Name: "others on the GPU", Adapter: idx, DedicatedMiB: int(n / mib)})
				src["ioreg-memory"] = "ok"
			}
		} else {
			src["ioreg-memory"] = "no In use system memory"
		}
	}
	return out
}

// DarwinInUseMiB is the whole Apple GPU's "In use system memory" (IOAccelerator), in MiB: what
// every program has wired for the GPU, the engine's minds included.
func DarwinInUseMiB(ctx context.Context, s probe.Sources) (int, bool) {
	b, err := s.Run(ctx, "ioreg", "-r", "-c", "IOAccelerator", "-w0")
	if err != nil {
		return 0, false
	}
	m := inUseRE.FindSubmatch(b)
	if m == nil {
		return 0, false
	}
	n, err := strconv.ParseInt(string(m[1]), 10, 64)
	if err != nil {
		return 0, false
	}
	return int(n / mib), true
}
