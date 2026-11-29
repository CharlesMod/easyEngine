package yield

import (
	"os"
	"path/filepath"
	"strconv"
	"unsafe"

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

// Openers: Windows has no device-open event; the per-process rows of the GPU Process Memory
// counters (read on the 1 s level, newcomers at MinNew) are the newcomer signal.
func (o *windowsOS) Openers(func(int) bool) map[int]string { return nil }

// Under walks pid's parents through one process snapshot (a pid whose parent has gone is not
// followed further).
func (o *windowsOS) Under(pid, anc int) bool {
	if pid <= 0 || anc <= 0 {
		return false
	}
	snap, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return false
	}
	defer windows.CloseHandle(snap)
	parent := map[int]int{}
	var e windows.ProcessEntry32
	e.Size = uint32(unsafe.Sizeof(e))
	for err = windows.Process32First(snap, &e); err == nil; err = windows.Process32Next(snap, &e) {
		parent[int(e.ProcessID)] = int(e.ParentProcessID)
	}
	for i := 0; i < 64 && pid > 0; i++ {
		pid = parent[pid]
		if pid == anc {
			return true
		}
	}
	return false
}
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
