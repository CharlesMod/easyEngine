package yield

import (
	"os"
	"path/filepath"
	"strconv"

	"golang.org/x/sys/windows"

	"golang.org/x/sys/windows/registry"

	"github.com/CharlesMod/easyEngine/host"
)

// SteamRegistry reads Steam's running app id; tests replace it.
type SteamRegistry interface {
	RunningAppID() (uint32, error)
}

type hkcuSteam struct{}

// RunningAppID reads HKCU\Software\Valve\Steam\RunningAppID (0: no game).
func (hkcuSteam) RunningAppID() (uint32, error) {
	k, err := registry.OpenKey(registry.CURRENT_USER, `Software\Valve\Steam`, registry.QUERY_VALUE)
	if err != nil {
		return 0, err
	}
	defer k.Close()
	v, _, err := k.GetIntegerValue("RunningAppID")
	return uint32(v), err
}

type windowsOS struct{ reg SteamRegistry }

// NewOS watches the real machine. On Windows the launcher signal is Steam's RunningAppID;
// there is no device-open signal (memory comes from the GPU Process Memory counters).
func NewOS() OS { return &windowsOS{reg: hkcuSteam{}} }

func newWindowsOS(r SteamRegistry) *windowsOS { return &windowsOS{reg: r} }

func (o *windowsOS) Launches() []Launch { return registryLaunches(o.reg) }

func registryLaunches(r SteamRegistry) []Launch {
	id, err := r.RunningAppID()
	if err != nil || id == 0 {
		return nil
	}
	return []Launch{{Kind: "steam-registry", AppID: strconv.FormatUint(uint64(id), 10)}}
}

func (o *windowsOS) Openers(func(int) bool) map[int]string { return nil }
func (o *windowsOS) Under(int, int) bool                   { return false }
func (o *windowsOS) Adapter(string)                        {}
func (o *windowsOS) Close()                                {}

// AppID reads the steam_appid.txt next to the process's executable ("" when there is none or
// the process cannot be opened).
func (o *windowsOS) AppID(pid int) string {
	if pid <= 0 {
		return ""
	}
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return ""
	}
	defer windows.CloseHandle(h)
	buf := make([]uint16, windows.MAX_LONG_PATH)
	n := uint32(len(buf))
	if err := windows.QueryFullProcessImageName(h, 0, &buf[0], &n); err != nil {
		return ""
	}
	return readAppID(os.ReadFile, filepath.Dir(windows.UTF16ToString(buf[:n])))
}

// Watch is the change of Steam's registry key, where RunningAppID lives. A test registry
// (newWindowsOS) gives no word.
func (o *windowsOS) Watch() Words {
	if _, real := o.reg.(hkcuSteam); !real {
		return Words{}
	}
	ch, stop, err := host.RegistryChanges("HKCU", `Software\Valve\Steam`)
	if err != nil {
		return Words{}
	}
	return Words{Launches: ch, Stop: stop}
}
