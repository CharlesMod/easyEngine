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
}

var nvmlBW struct {
	once sync.Once
	ok   bool

	getCount     func(*uint32) int32
	getHandle    func(uint32, *uintptr) int32
	getBusWidth  func(uintptr, *uint32) int32
	getMaxClock  func(uintptr, uint32, *uint32) int32
}

const nvmlClockMem = 2 // NVML_CLOCK_MEM

// nvmlMemorySpecs reads each NVIDIA GPU's hardware memory bus width (bits) and max memory
// clock (MHz) directly from libnvidia-ml.so.1 via purego. Returns nil when NVML is absent.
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
	for i := uint32(0); i < count; i++ {
		var h uintptr
		if nvmlBW.getHandle(i, &h) != 0 {
			continue
		}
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
	}
	return specs
}
