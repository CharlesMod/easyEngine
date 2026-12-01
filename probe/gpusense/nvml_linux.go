package gpusense

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/ebitengine/purego"
)

// NVML in the engine's own process (libnvidia-ml.so.1, opened at run time through purego: no cgo,
// and a machine with no NVIDIA driver simply has no NVML and keeps nvidia-smi or nothing). One read
// of every card's memory and processes costs microseconds, where starting nvidia-smi costs ~0.8 s
// of wall and ~0.24 s of system CPU on a P40 without persistence mode (the yield reads once a second).

var nv struct {
	once sync.Once
	err  error

	deviceGetCount        func(*uint32) int32
	deviceGetHandle       func(uint32, *uintptr) int32
	deviceGetMemoryInfo   func(uintptr, *nvmlMemory) int32
	deviceGetName         func(uintptr, *byte, uint32) int32
	deviceGetUUID         func(uintptr, *byte, uint32) int32
	deviceGetPciInfo      func(uintptr, *nvmlPci) int32
	deviceGetComputeProcs func(uintptr, *uint32, *nvmlProc) int32
	deviceGetGraphicProcs func(uintptr, *uint32, *nvmlProc) int32
}

type nvmlMemory struct{ Total, Free, Used uint64 }

type nvmlPci struct {
	BusIDLegacy                                [16]byte
	Domain, Bus, Device, DeviceID, SubSystemID uint32
	BusID                                      [32]byte
}

// nvmlProc is nvmlProcessInfo_t (v2 layout, which the _v3 and _v2 calls fill).
type nvmlProc struct {
	PID               uint32
	_                 uint32
	UsedGPUMemory     uint64
	GPUInstanceID     uint32
	ComputeInstanceID uint32
}

const nvmlInsufficientSize = 7

// nvmlOpen loads NVML once for the process's life.
func nvmlOpen() error {
	nv.once.Do(func() {
		if os.Getenv("EASY_ENGINE_NO_NVML") != "" { // nvidia-smi as before, to compare or to work round a driver
			nv.err = fmt.Errorf("nvml: off (EASY_ENGINE_NO_NVML)")
			return
		}
		lib, err := purego.Dlopen("libnvidia-ml.so.1", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			nv.err = fmt.Errorf("nvml: %v", err)
			return
		}
		has := func(name string) bool { _, err := purego.Dlsym(lib, name); return err == nil }
		pick := func(names ...string) string {
			for _, n := range names {
				if has(n) {
					return n
				}
			}
			return ""
		}
		for _, n := range []string{"nvmlInit_v2", "nvmlDeviceGetCount_v2", "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetMemoryInfo", "nvmlDeviceGetName", "nvmlDeviceGetUUID"} {
			if !has(n) {
				nv.err = fmt.Errorf("nvml: no %s", n)
				return
			}
		}
		pci := pick("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2")
		cps := pick("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2")
		gps := pick("nvmlDeviceGetGraphicsRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses_v2")
		if pci == "" || cps == "" || gps == "" {
			nv.err = fmt.Errorf("nvml: too old a driver (no v2 process or PCI calls)")
			return
		}
		var initV2 func() int32
		purego.RegisterLibFunc(&initV2, lib, "nvmlInit_v2")
		if r := initV2(); r != 0 {
			nv.err = fmt.Errorf("nvml: init: error %d", r)
			return
		}
		purego.RegisterLibFunc(&nv.deviceGetCount, lib, "nvmlDeviceGetCount_v2")
		purego.RegisterLibFunc(&nv.deviceGetHandle, lib, "nvmlDeviceGetHandleByIndex_v2")
		purego.RegisterLibFunc(&nv.deviceGetMemoryInfo, lib, "nvmlDeviceGetMemoryInfo")
		purego.RegisterLibFunc(&nv.deviceGetName, lib, "nvmlDeviceGetName")
		purego.RegisterLibFunc(&nv.deviceGetUUID, lib, "nvmlDeviceGetUUID")
		purego.RegisterLibFunc(&nv.deviceGetPciInfo, lib, pci)
		purego.RegisterLibFunc(&nv.deviceGetComputeProcs, lib, cps)
		purego.RegisterLibFunc(&nv.deviceGetGraphicProcs, lib, gps)
	})
	return nv.err
}

func cstr(b []byte) string {
	if i := strings.IndexByte(string(b), 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}

// nvmlRead is every NVIDIA card and the processes holding memory on it, as the cheap nvidia-smi
// read gives them (TestCheapReadEqualsXML's shapes): adapters in NVML's index order, processes by
// adapter, compute and graphics, names from /proc.
func nvmlRead(withProcs bool) ([]Adapter, []Process, error) {
	if err := nvmlOpen(); err != nil {
		return nil, nil, err
	}
	var n uint32
	if r := nv.deviceGetCount(&n); r != 0 {
		return nil, nil, fmt.Errorf("nvml: device count: error %d", r)
	}
	var as []Adapter
	var ps []Process
	buf := make([]byte, 96)
	for i := uint32(0); i < n; i++ {
		var h uintptr
		if r := nv.deviceGetHandle(i, &h); r != 0 {
			return nil, nil, fmt.Errorf("nvml: device %d: error %d", i, r)
		}
		a := Adapter{Index: int(i), Vendor: "nvidia", VendorID: 0x10de, UsedMiB: -1, Source: "nvml"}
		if nv.deviceGetName(h, &buf[0], uint32(len(buf))) == 0 {
			a.Name = cstr(buf)
		}
		if nv.deviceGetUUID(h, &buf[0], uint32(len(buf))) == 0 {
			a.UUID = cstr(buf)
		}
		var pci nvmlPci
		if nv.deviceGetPciInfo(h, &pci) == 0 {
			a.PCI = normPCI(cstr(pci.BusID[:]))
		}
		var m nvmlMemory
		if nv.deviceGetMemoryInfo(h, &m) == 0 {
			a.DedicatedMiB, a.UsedMiB = int(m.Total>>20), int(m.Used>>20)
		}
		as = append(as, a)
		if !withProcs {
			continue
		}
		for _, q := range []struct {
			get  func(uintptr, *uint32, *nvmlProc) int32
			kind string
		}{{nv.deviceGetComputeProcs, "compute"}, {nv.deviceGetGraphicProcs, "graphics"}} {
			procs := make([]nvmlProc, 32)
			for {
				c := uint32(len(procs))
				r := q.get(h, &c, &procs[0])
				if r == nvmlInsufficientSize {
					procs = make([]nvmlProc, c+8)
					continue
				}
				if r != 0 {
					c = 0
				}
				for _, p := range procs[:c] {
					mib := 0
					if p.UsedGPUMemory != ^uint64(0) {
						mib = int(p.UsedGPUMemory >> 20)
					}
					ps = append(ps, Process{PID: int(p.PID), Name: procName(int(p.PID)), Adapter: int(i), DedicatedMiB: mib, Kind: q.kind})
				}
				break
			}
		}
	}
	return as, ps, nil
}

// NVMLProcMiB is the card memory one process holds on every NVIDIA card (ok false without NVML).
func NVMLProcMiB(pid int) (int, bool) {
	_, ps, err := nvmlRead(true)
	if err != nil {
		return 0, false
	}
	sum := 0
	for _, p := range ps {
		if p.PID == pid {
			sum += p.DedicatedMiB
		}
	}
	return sum, true
}

// procName is a process's program name, as nvidia-smi's Name gives it (its file's base name).
func procName(pid int) string {
	if p, err := os.Readlink(fmt.Sprintf("/proc/%d/exe", pid)); err == nil {
		return filepath.Base(p)
	}
	if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid)); err == nil {
		return strings.TrimSpace(string(b))
	}
	return ""
}
