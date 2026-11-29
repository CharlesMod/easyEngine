//go:build !linux && !windows

package yield

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"

	"github.com/CharlesMod/easyEngine/host"
)

type otherOS struct{ vdf string }

// NewOS watches the real machine. On macOS the launcher signal is Steam's RunningAppID in
// ~/Library/Application Support/Steam/registry.vdf; there is no device-open signal and no
// per-process GPU memory (unified memory).
func NewOS() OS {
	home, _ := os.UserHomeDir()
	return &otherOS{vdf: filepath.Join(home, "Library", "Application Support", "Steam", "registry.vdf")}
}

func (o *otherOS) Launches() []Launch {
	b, err := os.ReadFile(o.vdf)
	if err != nil {
		return nil
	}
	if id := ParseRegistryVDF(b); id != "" {
		return []Launch{{Kind: "steam-registry", AppID: id}}
	}
	return nil
}

// Openers are the processes that opened the GPU (macOS: the IOUserClientCreator of each GPU
// user client in ioreg), skipping those skip says. It is read on the 1 s level; macOS gives no
// event for an open.
func (o *otherOS) Openers(skip func(pid int) bool) map[int]string {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out := map[int]string{}
	for pid, name := range gpusense.DarwinClients(ctx, probe.OSSources{}) {
		if skip == nil || !skip(pid) {
			out[pid] = name
		}
	}
	return out
}

// Under walks pid's parents with `ps -o ppid=` (no cgo).
func (o *otherOS) Under(pid, anc int) bool {
	for i := 0; i < 64 && pid > 1 && anc > 0; i++ {
		b, err := exec.Command("ps", "-o", "ppid=", "-p", strconv.Itoa(pid)).Output()
		if err != nil {
			return false
		}
		pid, err = strconv.Atoi(strings.TrimSpace(string(b)))
		if err != nil {
			return false
		}
		if pid == anc {
			return true
		}
	}
	return false
}
func (o *otherOS) Adapter(string)                        {}
func (o *otherOS) Close()                                {}

// Watch is the change of registry.vdf, where Steam keeps RunningAppID.
func (o *otherOS) Watch() Words {
	ch, stop, err := host.Changes(o.vdf)
	if err != nil {
		return Words{}
	}
	return Words{Launches: ch, Stop: stop}
}
