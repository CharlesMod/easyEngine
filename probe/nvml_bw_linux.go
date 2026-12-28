//go:build linux

package probe

import (
	"os"
	"sync"

	"github.com/ebitengine/purego"
)

type nvmlMemSpec struct {
	BusWidthBits   int
	MaxMemClockMHz int
	NVLinkPeers    []int // sorted NVML device indices with confirmed bidirectional NVLink P2P
}

var nvmlBW struct {
	once sync.Once
	ok   bool

	getCount       func(*uint32) int32
	getHandle      func(uint32, *uintptr) int32
	getBusWidth    func(uintptr, *uint32) int32
	getMaxClock    func(uintptr, uint32, *uint32) int32
	getNvLinkState func(uintptr, uint32, *uint32) int32
	getP2PStatus   func(uintptr, uintptr, uint32, *int32) int32
}

const (
	nvmlClockMem        = 2  // NVML_CLOCK_MEM
	nvmlMaxLinks        = 18 // max NVLink lanes across Volta..Blackwell
	nvmlFeatureEnabled  = 1  // NVML_FEATURE_ENABLED
	nvmlP2PCapsRead     = 0  // NVML_P2P_CAPS_INDEX_READ
	nvmlP2PCapsWrite    = 1  // NVML_P2P_CAPS_INDEX_WRITE
	nvmlP2PCapsNVLink   = 2  // NVML_P2P_CAPS_INDEX_NVLINK
	nvmlP2PStatusOK     = 0  // NVML_P2P_STATUS_OK
)

// nvmlMemorySpecs reads each NVIDIA GPU's hardware memory bus width (bits), max memory clock
// (MHz), and confirmed bidirectional NVLink P2P peers directly from libnvidia-ml.so.1 via purego.
// Returns nil when NVML is absent.
func nvmlMemorySpecs() []nvmlMemSpec {
	nvmlBW.once.Do(func() {
		if os.Getenv("EASY_ENGINE_NO_NVML") != "" {
			return
		}
		lib, err := purego.Dlopen("libnvidia-ml.so.1", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			return
		}
		has := func(name string) bool { _, err := purego.Dlsym(lib, name); return err == nil }
		for _, n := range []string{"nvmlInit_v2", "nvmlDeviceGetCount_v2", "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetMemoryBusWidth"} {
			if !has(n) {
				return
			}
		}
		var initV2 func() int32
		purego.RegisterLibFunc(&initV2, lib, "nvmlInit_v2")
		if initV2() != 0 {
			return
		}
		purego.RegisterLibFunc(&nvmlBW.getCount, lib, "nvmlDeviceGetCount_v2")
		purego.RegisterLibFunc(&nvmlBW.getHandle, lib, "nvmlDeviceGetHandleByIndex_v2")
		purego.RegisterLibFunc(&nvmlBW.getBusWidth, lib, "nvmlDeviceGetMemoryBusWidth")
		if has("nvmlDeviceGetMaxClockInfo") {
			purego.RegisterLibFunc(&nvmlBW.getMaxClock, lib, "nvmlDeviceGetMaxClockInfo")
		}
		if has("nvmlDeviceGetNvLinkState") {
			purego.RegisterLibFunc(&nvmlBW.getNvLinkState, lib, "nvmlDeviceGetNvLinkState")
		}
		if has("nvmlDeviceGetP2PStatus") {
			purego.RegisterLibFunc(&nvmlBW.getP2PStatus, lib, "nvmlDeviceGetP2PStatus")
		}
		nvmlBW.ok = true
	})
	if !nvmlBW.ok {
		return nil
	}
	var count uint32
	if nvmlBW.getCount(&count) != 0 || count == 0 {
		return nil
	}
	specs := make([]nvmlMemSpec, count)
	handles := make([]uintptr, count)
	hasActiveLink := make([]bool, count)
	for i := uint32(0); i < count; i++ {
		var h uintptr
		if nvmlBW.getHandle(i, &h) != 0 {
			continue
		}
		handles[i] = h
		var bw uint32
		if nvmlBW.getBusWidth(h, &bw) == 0 {
			specs[i].BusWidthBits = int(bw)
		}
		if nvmlBW.getMaxClock != nil {
			var clk uint32
			if nvmlBW.getMaxClock(h, nvmlClockMem, &clk) == 0 {
				specs[i].MaxMemClockMHz = int(clk)
			}
		}
		if nvmlBW.getNvLinkState != nil {
			for link := uint32(0); link < nvmlMaxLinks; link++ {
				var state uint32
				if nvmlBW.getNvLinkState(h, link, &state) == 0 && state == nvmlFeatureEnabled {
					hasActiveLink[i] = true
					break
				}
			}
		}
	}
	if count > 1 && nvmlBW.getNvLinkState != nil && nvmlBW.getP2PStatus != nil {
		for i := uint32(0); i < count; i++ {
			if handles[i] == 0 || !hasActiveLink[i] {
				continue
			}
			for j := i + 1; j < count; j++ {
				if handles[j] == 0 || !hasActiveLink[j] {
					continue
				}
				if nvmlPairHasNVLinkP2P(handles[i], handles[j]) {
					specs[i].NVLinkPeers = append(specs[i].NVLinkPeers, int(j))
					specs[j].NVLinkPeers = append(specs[j].NVLinkPeers, int(i))
				}
			}
		}
	}
	return specs
}

// nvmlPairHasNVLinkP2P verifies bidirectional P2P READ, WRITE, and NVLINK capability between two GPU handles.
func nvmlPairHasNVLinkP2P(a, b uintptr) bool {
	pairs := [2][2]uintptr{{a, b}, {b, a}}
	caps := [3]uint32{nvmlP2PCapsRead, nvmlP2PCapsWrite, nvmlP2PCapsNVLink}
	for _, p := range pairs {
		for _, capIdx := range caps {
			status := int32(-1)
			if nvmlBW.getP2PStatus(p[0], p[1], capIdx, &status) != 0 || status != nvmlP2PStatusOK {
				return false
			}
		}
	}
	return true
}
