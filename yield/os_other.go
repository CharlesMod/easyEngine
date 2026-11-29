//go:build !linux && !windows

package yield

import (
	"os"
	"path/filepath"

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

// Openers: none. On a Mac nearly every application opens the GPU (a browser tab, a window), so
// an open is no sign of another application's use, as /dev/nvidia's is on Linux; the GPU's
// clients are read as rows of 0 MiB by gpusense (under MinNew), and another application's use
// is the "others on the GPU" row growing past the Floor (128 MiB).
func (o *otherOS) Openers(func(int) bool) map[int]string { return nil }

// Under walks pid's parents (parentOf: the kernel's process table on macOS, read in place).
func (o *otherOS) Under(pid, anc int) bool {
	for i := 0; i < 64 && pid > 1 && anc > 0; i++ {
		var ok bool
		if pid, ok = parentOf(pid); !ok {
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
