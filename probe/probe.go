// Package probe reads the machine's CPU, RAM, disk and GPUs. Every source (commands, files,
// disk) sits behind the Sources interface so tests feed real captured output through fakes.
package probe

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/CharlesMod/easyEngine/dirs"
)

type GPU struct {
	Index         int    `json:"index"`
	Vendor        string `json:"vendor"` // nvidia | amd | intel | apple | other
	Name          string `json:"name"`
	VRAMTotalMiB  int    `json:"vram_total_mib"`
	VRAMUsedMiB   int    `json:"vram_used_mib"` // all processes, ours included
	UnifiedMemory bool   `json:"unified_memory"`
	Source        string `json:"source"`                // nvidia-smi | sysfs | sysctl | llama-list-devices | wmi
	Driver         string           `json:"driver,omitempty"`            // NVIDIA driver version from nvidia-smi ("580.95.05"); empty when not read
	ComputeCap     string           `json:"compute_cap,omitempty"`       // NVIDIA CUDA compute capability ("6.0", "6.1", "12.0"); empty when not read
	GFXArch        string           `json:"gfx_arch,omitempty"`          // AMD GFX target architecture ("gfx1030", "gfx1100", "gfx1201"); empty when not read
	PeakBWGbps     float64          `json:"peak_bw_gbps,omitempty"`    // peak memory bandwidth (GB/s), live from bus*clock or nominal table; 0 unknown
	MemBusWidth    int              `json:"mem_bus_width,omitempty"`   // hardware memory bus width in bits (e.g. 256, 384, 4096); 0 unknown
	MaxMemClockMHz int              `json:"max_mem_clock_mhz,omitempty"` // max memory clock in MHz; 0 unknown
	MemUtilPct     *int             `json:"mem_util_pct,omitempty"`    // memory controller utilization (%) from nvidia-smi; nil unknown
	PCIeGen        int              `json:"pcie_gen,omitempty"`        // current PCIe link generation (1..5); 0 unknown
	PCIeWidth      int              `json:"pcie_width,omitempty"`      // current PCIe link width (e.g. 8, 16); 0 unknown
	PCIeMaxGen     int              `json:"pcie_max_gen,omitempty"`    // max PCIe link generation (handles idle ASPM downclocking); 0 unknown
	PCIeMaxWidth   int              `json:"pcie_max_width,omitempty"`  // max PCIe link width; 0 unknown
	PCIeBWGbps     float64          `json:"pcie_bw_gbps,omitempty"`    // effective unidirectional PCIe payload bandwidth (GB/s); 0 unknown
	PCIBusID       string           `json:"pci_bus_id,omitempty"`      // normalized PCI bus address ("0000:01:00.0"); empty unknown
	NUMANode       *int             `json:"numa_node,omitempty"`       // Linux PCI NUMA node (0, 1, ... or -1 on single-socket); nil unknown
	NVLinkPeers    []int            `json:"nvlink_peers,omitempty"`    // GPU indices with confirmed bidirectional NVLink P2P
	Capabilities   *GPUCapabilities `json:"capabilities,omitempty"`    // derived hardware traits (FP16, DP4A, Tensor Cores, CUDA graphs, PDL)

	sysfsPath string // unexported: lets Others re-read live use
}

type Hardware struct {
	OS            string `json:"os"`
	Arch          string `json:"arch"`
	CPUName       string `json:"cpu_name"`
	Cores         int    `json:"cores"`
	PhysicalCores int    `json:"physical_cores,omitempty"` // distinct physical CPU cores (0 unknown)
	L3Cores       int    `json:"l3_cores,omitempty"`       // physical cores per symmetric L3 CCD on multi-CCD CPUs (0 single/unknown)
	HybridCPU     bool   `json:"hybrid_cpu,omitempty"`     // Intel hybrid P+E core architecture
	AVX2          bool   `json:"avx2"`
	RAMTotalMiB   int    `json:"ram_total_mib"`
	RAMAvailMiB   int    `json:"ram_avail_mib"`
	DiskFreeMiB   int    `json:"disk_free_mib"` // on the data dir's filesystem
	GPUs          []GPU  `json:"gpus"`
}

// Sources is everything the probe reads from the machine.
type Sources interface {
	Platform() (goos, goarch string)
	// Run executes a command and returns stdout. An error means the command is missing or failed.
	Run(ctx context.Context, name string, args ...string) ([]byte, error)
	ReadFile(path string) ([]byte, error)
	Glob(pattern string) ([]string, error)
	DiskFreeMiB(path string) (int, error)
	NumCPU() int
}

const mib = 1 << 20

// Probe inspects the real machine.
func Probe(ctx context.Context) (Hardware, error) { return ProbeWith(ctx, OSSources{}) }

// ProbeWith inspects whatever the given sources describe. It errors only when nothing about
// the machine could be read; partial results are returned with a nil error.
func ProbeWith(ctx context.Context, s Sources) (Hardware, error) {
	goos, goarch := s.Platform()
	hw := Hardware{OS: goos, Arch: goarch, Cores: s.NumCPU()}
	var errs []error
	switch goos {
	case "linux":
		if err := probeLinuxHost(s, &hw); err != nil {
			errs = append(errs, err)
		}
	case "darwin":
		if err := probeDarwinHost(ctx, s, &hw); err != nil {
			errs = append(errs, err)
		}
	case "windows":
		if err := probeWindowsHost(ctx, s, &hw); err != nil {
			errs = append(errs, err)
		}
	}
	if d, err := s.DiskFreeMiB(dirs.Data()); err == nil {
		hw.DiskFreeMiB = d
	}

	if out, err := s.Run(ctx, "nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"); err == nil {
		gs := ParseNvidiaSMI(string(out))
		// The driver picks the CUDA build (catalog.Backends): asked apart so the line above keeps its shape.
		if dv, err := s.Run(ctx, "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"); err == nil {
			if d := firstLine(string(dv)); d != "" {
				for i := range gs {
					gs[i].Driver = d
				}
			}
		}
		if cc, err := s.Run(ctx, "nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"); err == nil {
			lines := nonEmptyLines(string(cc))
			for i := range gs {
				if i < len(lines) {
					gs[i].ComputeCap = lines[i]
				}
			}
		}
		if tl, err := s.Run(ctx, "nvidia-smi", "--query-gpu=utilization.memory,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,clocks.max.memory,pci.bus_id", "--format=csv,noheader,nounits"); err == nil {
			applyNvidiaTelemetry(gs, string(tl))
		} else if tl, err := s.Run(ctx, "nvidia-smi", "--query-gpu=utilization.memory,pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader,nounits"); err == nil {
			applyNvidiaTelemetry(gs, string(tl))
		}
		if _, isOS := s.(OSSources); isOS {
			if specs := nvmlMemorySpecs(); len(specs) > 0 {
				for i := range gs {
					if idx := gs[i].Index; idx >= 0 && idx < len(specs) {
						if specs[idx].BusWidthBits > 0 {
							gs[i].MemBusWidth = specs[idx].BusWidthBits
						}
						if gs[i].MaxMemClockMHz == 0 && specs[idx].MaxMemClockMHz > 0 {
							gs[i].MaxMemClockMHz = specs[idx].MaxMemClockMHz
						}
						if len(specs[idx].NVLinkPeers) > 0 {
							gs[i].NVLinkPeers = append([]int(nil), specs[idx].NVLinkPeers...)
						}
					}
				}
			}
		}
		if goos == "linux" {
			for i := range gs {
				if gs[i].PCIBusID != "" {
					if b, err := s.ReadFile("/sys/bus/pci/devices/" + gs[i].PCIBusID + "/numa_node"); err == nil {
						if n, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
							v := n
							gs[i].NUMANode = &v
						}
					}
				}
			}
		}
		hw.GPUs = append(hw.GPUs, gs...)
	}
	switch goos {
	case "linux":
		hw.GPUs = append(hw.GPUs, probeSysfsGPUs(s, len(hw.GPUs))...)
	case "darwin":
		if goarch == "arm64" && hw.RAMTotalMiB > 0 {
			hw.GPUs = append(hw.GPUs, GPU{Index: 0, Vendor: "apple", Name: hw.CPUName,
				VRAMTotalMiB: AppleGPUMiB(hw.RAMTotalMiB, WiredLimitMiB(ctx, s)), UnifiedMemory: true, Source: "sysctl"})
		}
	case "windows":
		hw.GPUs = append(hw.GPUs, windowsGPUs(ctx, s, hw.GPUs)...)
	}
	for i := range hw.GPUs {
		if hw.GPUs[i].Source != "nvidia-smi" { // nvidia-smi's own index is what -i takes
			hw.GPUs[i].Index = i
		}
		if live := LivePeakBandwidthGBs(hw.GPUs[i].MemBusWidth, hw.GPUs[i].MaxMemClockMHz); live > 0 {
			hw.GPUs[i].PeakBWGbps = live
		} else if hw.GPUs[i].PeakBWGbps == 0 {
			hw.GPUs[i].PeakBWGbps = PeakBandwidthGBs(hw.GPUs[i].Name)
		}
		if pbw := PCIeBandwidthGBs(EffectivePCIeGen(hw.GPUs[i]), EffectivePCIeWidth(hw.GPUs[i])); pbw > 0 {
			hw.GPUs[i].PCIeBWGbps = pbw
		}
		caps := DeriveCapabilities(hw.GPUs[i])
		hw.GPUs[i].Capabilities = &caps
	}
	if hw.RAMTotalMiB == 0 && hw.CPUName == "" && len(hw.GPUs) == 0 {
		return hw, fmt.Errorf("probe: nothing readable: %w", errors.Join(errs...))
	}
	return hw, nil
}

// ---- nvidia-smi ----

// ParseNvidiaSMI parses `--query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits`.
func ParseNvidiaSMI(out string) []GPU {
	var gs []GPU
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		f := strings.Split(line, ",")
		if len(f) < 4 {
			continue
		}
		idx, err := strconv.Atoi(strings.TrimSpace(f[0]))
		if err != nil {
			continue
		}
		name := strings.TrimSpace(strings.Join(f[1:len(f)-2], ","))
		gs = append(gs, GPU{
			Index: idx, Vendor: "nvidia", Name: name,
			VRAMTotalMiB: atoiMiB(f[len(f)-2]), VRAMUsedMiB: atoiMiB(f[len(f)-1]),
			Source: "nvidia-smi", PeakBWGbps: PeakBandwidthGBs(name),
		})
	}
	return gs
}

// applyNvidiaTelemetry parses 3-column (`utilization.memory,pcie.link.gen.current,pcie.link.width.current`)
// or 7-column (`...,pcie.link.gen.max,pcie.link.width.max,clocks.max.memory,pci.bus_id`) nvidia-smi output.
func applyNvidiaTelemetry(gs []GPU, out string) {
	lines := nonEmptyLines(out)
	for i := range gs {
		if i >= len(lines) {
			break
		}
		f := strings.Split(lines[i], ",")
		if len(f) < 3 {
			continue
		}
		if u, err := strconv.Atoi(strings.TrimSpace(f[0])); err == nil && u >= 0 {
			v := u
			gs[i].MemUtilPct = &v
		}
		if gen, err := strconv.Atoi(strings.TrimSpace(f[1])); err == nil && gen > 0 {
			gs[i].PCIeGen = gen
		}
		if w, err := strconv.Atoi(strings.TrimSpace(f[2])); err == nil && w > 0 {
			gs[i].PCIeWidth = w
		}
		if len(f) >= 5 {
			if mg, err := strconv.Atoi(strings.TrimSpace(f[3])); err == nil && mg > 0 {
				gs[i].PCIeMaxGen = mg
			}
			if mw, err := strconv.Atoi(strings.TrimSpace(f[4])); err == nil && mw > 0 {
				gs[i].PCIeMaxWidth = mw
			}
		}
		if len(f) >= 6 {
			if clk, err := strconv.Atoi(strings.TrimSpace(f[5])); err == nil && clk > 0 {
				gs[i].MaxMemClockMHz = clk
			}
		}
		if len(f) >= 7 {
			gs[i].PCIBusID = normPCIBusID(f[6])
		}
	}
}

func normPCIBusID(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if len(s) == 16 && strings.HasPrefix(s, "00000000:") {
		return s[4:]
	}
	return s
}

// firstLine is the first non-empty line of s, trimmed.
func firstLine(s string) string {
	for _, l := range strings.Split(s, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			return l
		}
	}
	return ""
}

func nonEmptyLines(s string) []string {
	var out []string
	for _, l := range strings.Split(s, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			out = append(out, l)
		}
	}
	return out
}

func atoiMiB(s string) int {
	n, err := strconv.Atoi(strings.TrimSpace(s)) // "[N/A]" and friends -> 0
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// Others returns the VRAM, in MiB, used on gpu by processes that are not ours: the card's
// live used memory minus what our own pids hold (nvidia-smi --query-compute-apps). Where the
// per-process split is unavailable (non-NVIDIA, Windows WDDM) it returns the card's total use,
// and the caller should subtract its own calibrated figure.
func Others(ctx context.Context, gpu GPU, ourPIDs []int) (int, error) {
	return OthersWith(ctx, OSSources{}, gpu, ourPIDs)
}

func OthersWith(ctx context.Context, s Sources, gpu GPU, ourPIDs []int) (int, error) {
	switch gpu.Vendor {
	case "nvidia":
		idx := strconv.Itoa(gpu.Index)
		out, err := s.Run(ctx, "nvidia-smi", "-i", idx, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits")
		if err != nil {
			return 0, fmt.Errorf("nvidia-smi: %w", err)
		}
		uuid, used, ok := parseUUIDUsed(string(out))
		if !ok {
			return 0, fmt.Errorf("nvidia-smi: cannot parse %q", strings.TrimSpace(string(out)))
		}
		out, err = s.Run(ctx, "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")
		if err != nil {
			return used, nil // no per-process data: everything counts as others
		}
		ours := 0
		want := map[int]bool{}
		for _, p := range ourPIDs {
			want[p] = true
		}
		for _, a := range ParseComputeApps(string(out)) {
			if a.UUID == uuid && want[a.PID] {
				ours += a.UsedMiB
			}
		}
		if o := used - ours; o > 0 {
			return o, nil
		}
		return 0, nil
	default:
		if gpu.Source == "sysfs" && gpu.sysfsPath != "" {
			if b, err := s.ReadFile(gpu.sysfsPath + "/mem_info_vram_used"); err == nil {
				if n, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64); err == nil {
					return int(n / mib), nil
				}
			}
		}
		return gpu.VRAMUsedMiB, nil
	}
}

func parseUUIDUsed(out string) (uuid string, used int, ok bool) {
	line := strings.TrimSpace(strings.SplitN(strings.TrimSpace(out), "\n", 2)[0])
	f := strings.Split(line, ",")
	if len(f) != 2 {
		return "", 0, false
	}
	return strings.TrimSpace(f[0]), atoiMiB(f[1]), true
}

type ComputeApp struct {
	UUID    string
	PID     int
	UsedMiB int
}

// ParseComputeApps parses `--query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits`.
func ParseComputeApps(out string) []ComputeApp {
	var as []ComputeApp
	for _, line := range strings.Split(out, "\n") {
		f := strings.Split(strings.TrimSpace(line), ",")
		if len(f) != 3 {
			continue // also covers "No running processes found"
		}
		pid, err := strconv.Atoi(strings.TrimSpace(f[1]))
		if err != nil {
			continue
		}
		as = append(as, ComputeApp{UUID: strings.TrimSpace(f[0]), PID: pid, UsedMiB: atoiMiB(f[2])})
	}
	return as
}

// ---- Linux ----

func probeLinuxHost(s Sources, hw *Hardware) error {
	mem, err := s.ReadFile("/proc/meminfo")
	if err != nil {
		return err
	}
	hw.RAMTotalMiB, hw.RAMAvailMiB = ParseMeminfo(string(mem))
	hw.RAMTotalMiB, hw.RAMAvailMiB = clampLinuxCgroupMem(s, hw.RAMTotalMiB, hw.RAMAvailMiB)
	if cpu, err := s.ReadFile("/proc/cpuinfo"); err == nil {
		hw.CPUName, hw.AVX2 = ParseCPUInfo(string(cpu))
		probeLinuxCPUTopology(s, hw, string(cpu))
	} else {
		probeLinuxCPUTopology(s, hw, "")
	}
	return nil
}

// clampLinuxCgroupMem clamps host RAM totals/availability to the tightest Linux cgroup v2
// memory.max limit along the current process's cgroup hierarchy (containers, Docker, systemd slices).
func clampLinuxCgroupMem(s Sources, totalMiB, availMiB int) (int, int) {
	cg, err := s.ReadFile("/proc/self/cgroup")
	if err != nil {
		return totalMiB, availMiB
	}
	var rel string
	found := false
	for _, line := range strings.Split(string(cg), "\n") {
		line = strings.TrimSpace(line)
		if rest, ok := strings.CutPrefix(line, "0::"); ok {
			rel = strings.TrimSpace(rest)
			found = true
			break
		}
	}
	if !found {
		return totalMiB, availMiB
	}
	// Reject traversal segments before building sysfs paths.
	for _, seg := range strings.Split(rel, "/") {
		if seg == ".." {
			return totalMiB, availMiB
		}
	}
	rel = strings.Trim(rel, "/")
	var parts []string
	if rel != "" {
		parts = strings.Split(rel, "/")
	}
	const root = "/sys/fs/cgroup"
	for depth := len(parts); depth >= 0; depth-- {
		dir := root
		if depth > 0 {
			dir = root + "/" + strings.Join(parts[:depth], "/")
		}
		rawMax, err := s.ReadFile(dir + "/memory.max")
		if err != nil {
			continue
		}
		maxStr := strings.TrimSpace(string(rawMax))
		if maxStr == "" || maxStr == "max" {
			continue
		}
		limitBytes, err := strconv.ParseInt(maxStr, 10, 64)
		if err != nil || limitBytes <= 0 {
			continue
		}
		limitMiB := int(limitBytes / mib)
		if totalMiB == 0 || limitMiB < totalMiB {
			totalMiB = limitMiB
		}
		if rawCur, err := s.ReadFile(dir + "/memory.current"); err == nil {
			if curBytes, err := strconv.ParseInt(strings.TrimSpace(string(rawCur)), 10, 64); err == nil && curBytes >= 0 {
				headroomBytes := limitBytes - curBytes
				if headroomBytes < 0 {
					headroomBytes = 0
				}
				headroomMiB := int(headroomBytes / mib)
				if headroomMiB < availMiB {
					availMiB = headroomMiB
				}
			}
		}
		if availMiB > totalMiB {
			availMiB = totalMiB
		}
	}
	return totalMiB, availMiB
}

// ParseMeminfo returns MemTotal and MemAvailable (MemFree+Cached as a fallback) in MiB.
func ParseMeminfo(s string) (total, avail int) {
	kv := map[string]int{}
	for _, line := range strings.Split(s, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		f := strings.Fields(v)
		if len(f) == 0 {
			continue
		}
		n, err := strconv.Atoi(f[0])
		if err != nil {
			continue
		}
		kv[k] = n
	}
	total = kv["MemTotal"] / 1024
	if a, ok := kv["MemAvailable"]; ok {
		avail = a / 1024
	} else {
		avail = (kv["MemFree"] + kv["Cached"]) / 1024
	}
	return
}

// ParseCPUInfo returns the first model name and whether the flags include avx2.
func ParseCPUInfo(s string) (name string, avx2 bool) {
	for _, line := range strings.Split(s, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		switch {
		case name == "" && (k == "model name" || k == "Model Name" || k == "Hardware" || k == "cpu model"):
			name = v
		case k == "flags":
			for _, f := range strings.Fields(v) {
				if f == "avx2" {
					avx2 = true
				}
			}
		}
	}
	return
}

var cardRe = regexp.MustCompile(`/card(\d+)/device$`)

func probeSysfsGPUs(s Sources, startIdx int) []GPU {
	devs, _ := s.Glob("/sys/class/drm/card*/device")
	sort.Strings(devs)
	var gs []GPU
	for _, d := range devs {
		if !cardRe.MatchString(d) {
			continue
		}
		vb, err := s.ReadFile(d + "/vendor")
		if err != nil {
			continue
		}
		vendor := sysfsVendor(strings.TrimSpace(string(vb)))
		if vendor == "nvidia" || vendor == "" {
			continue // NVIDIA is covered by nvidia-smi
		}
		tb, err := s.ReadFile(d + "/mem_info_vram_total")
		if err != nil {
			continue // integrated parts without dedicated VRAM
		}
		total, err := strconv.ParseInt(strings.TrimSpace(string(tb)), 10, 64)
		if err != nil || total <= 0 {
			continue
		}
		var used int64
		if ub, err := s.ReadFile(d + "/mem_info_vram_used"); err == nil {
			used, _ = strconv.ParseInt(strings.TrimSpace(string(ub)), 10, 64)
		}
		name := ""
		if nb, err := s.ReadFile(d + "/product_name"); err == nil {
			name = strings.TrimSpace(string(nb))
		}
		if name == "" {
			dev := ""
			if db, err := s.ReadFile(d + "/device"); err == nil {
				dev = strings.TrimSpace(string(db))
			}
			name = strings.ToUpper(vendor[:1]) + vendor[1:] + " GPU " + dev
			name = strings.TrimSpace(name)
		}
		g := GPU{
			Index: startIdx + len(gs), Vendor: vendor, Name: name,
			VRAMTotalMiB: int(total / mib), VRAMUsedMiB: int(used / mib),
			Source: "sysfs", sysfsPath: d,
		}
		if b, err := s.ReadFile(d + "/current_link_speed"); err == nil {
			g.PCIeGen = parseSysfsPCIeGen(string(b))
		}
		if b, err := s.ReadFile(d + "/max_link_speed"); err == nil {
			g.PCIeMaxGen = parseSysfsPCIeGen(string(b))
		}
		if b, err := s.ReadFile(d + "/current_link_width"); err == nil {
			g.PCIeWidth = parseSysfsPositiveInt(string(b))
		}
		if b, err := s.ReadFile(d + "/max_link_width"); err == nil {
			g.PCIeMaxWidth = parseSysfsPositiveInt(string(b))
		}
		if b, err := s.ReadFile(d + "/numa_node"); err == nil {
			if n, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
				v := n
				g.NUMANode = &v
			}
		}
		if b, err := s.ReadFile(d + "/uevent"); err == nil {
			for _, line := range strings.Split(string(b), "\n") {
				if v, ok := strings.CutPrefix(strings.TrimSpace(line), "PCI_SLOT_NAME="); ok {
					g.PCIBusID = normPCIBusID(v)
				}
			}
		}
		if vendor == "amd" {
			if arch := probeSysfsAMDGFXArch(s, d, g); arch != "" {
				g.GFXArch = arch
			}
		}
		gs = append(gs, g)
	}
	return gs
}

// parseSysfsPCIeGen parses Linux sysfs link speed strings such as "16.0 GT/s PCIe" into PCIe gen (1..6).
func parseSysfsPCIeGen(raw string) int {
	f := strings.Fields(strings.TrimSpace(raw))
	if len(f) == 0 {
		return 0
	}
	speed, err := strconv.ParseFloat(f[0], 64)
	if err != nil || speed <= 0 {
		return 0
	}
	switch {
	case speed >= 60:
		return 6
	case speed >= 30:
		return 5
	case speed >= 15:
		return 4
	case speed >= 7.5:
		return 3
	case speed >= 4.5:
		return 2
	case speed >= 2.0:
		return 1
	default:
		return 0
	}
}

func parseSysfsPositiveInt(raw string) int {
	n, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || n <= 0 {
		return 0
	}
	return n
}

// parseKFDGfxTargetVersion converts Linux KFD's gfx_target_version integer (e.g. 110000 -> "gfx1100",
// 100300 -> "gfx1030", 120001 -> "gfx1201") into its canonical gfx string.
func parseKFDGfxTargetVersion(v int) string {
	if v < 80000 {
		return ""
	}
	maj := v / 10000
	minor := (v / 100) % 100
	step := v % 100
	if minor >= 16 || step >= 16 {
		return ""
	}
	return fmt.Sprintf("gfx%d%x%x", maj, minor, step)
}

func probeSysfsAMDGFXArch(s Sources, sysfsDir string, g GPU) string {
	if b, err := s.ReadFile(sysfsDir + "/gfx_arch"); err == nil {
		if arch := strings.ToLower(strings.TrimSpace(string(b))); strings.HasPrefix(arch, "gfx") {
			return arch
		}
	}
	nodes, _ := s.Glob("/sys/class/kfd/kfd/topology/nodes/*/properties")
	sort.Strings(nodes)
	var fallback string
	wantDomain, wantLoc, hasBus := parsePCIBusLocation(g.PCIBusID)
	for _, p := range nodes {
		b, err := s.ReadFile(p)
		if err != nil {
			continue
		}
		var gfxVer, domain, loc int
		var hasDom, hasLoc bool
		for _, line := range strings.Split(string(b), "\n") {
			fields := strings.Fields(line)
			if len(fields) != 2 {
				continue
			}
			n, err := strconv.Atoi(fields[1])
			if err != nil {
				continue
			}
			switch fields[0] {
			case "gfx_target_version":
				gfxVer = n
			case "domain":
				domain = n
				hasDom = true
			case "location_id":
				loc = n
				hasLoc = true
			}
		}
		arch := parseKFDGfxTargetVersion(gfxVer)
		if arch == "" {
			continue
		}
		if hasBus && hasDom && hasLoc && domain == wantDomain && loc == wantLoc {
			return arch
		}
		if fallback == "" {
			fallback = arch
		}
	}
	if !hasBus && fallback != "" {
		return fallback
	}
	return AMDGFXArch(g)
}

// parsePCIBusLocation parses "dddd:bb:dd.f" into KFD's (domain, location_id = bus<<8 | dev<<3 | func).
func parsePCIBusLocation(busID string) (domain, loc int, ok bool) {
	if busID == "" {
		return 0, 0, false
	}
	parts := strings.Split(busID, ":")
	if len(parts) != 3 {
		return 0, 0, false
	}
	df := strings.Split(parts[2], ".")
	if len(df) != 2 {
		return 0, 0, false
	}
	dom, e1 := strconv.ParseInt(parts[0], 16, 32)
	bus, e2 := strconv.ParseInt(parts[1], 16, 32)
	dev, e3 := strconv.ParseInt(df[0], 16, 32)
	fn, e4 := strconv.ParseInt(df[1], 16, 32)
	if e1 != nil || e2 != nil || e3 != nil || e4 != nil {
		return 0, 0, false
	}
	return int(dom), int((bus << 8) | (dev << 3) | fn), true
}

func sysfsVendor(id string) string {
	switch strings.ToLower(id) {
	case "0x1002":
		return "amd"
	case "0x8086":
		return "intel"
	case "0x10de":
		return "nvidia"
	}
	return "other"
}

// ---- macOS ----

func probeDarwinHost(ctx context.Context, s Sources, hw *Hardware) error {
	out, err := s.Run(ctx, "sysctl", "-n", "hw.memsize", "machdep.cpu.brand_string", "hw.logicalcpu")
	if err != nil {
		return err
	}
	lines := strings.Split(strings.TrimRight(string(out), "\n"), "\n")
	if len(lines) >= 1 {
		if n, err := strconv.ParseInt(strings.TrimSpace(lines[0]), 10, 64); err == nil {
			hw.RAMTotalMiB = int(n / mib)
		}
	}
	if len(lines) >= 2 {
		hw.CPUName = strings.TrimSpace(lines[1])
	}
	if len(lines) >= 3 {
		if n, err := strconv.Atoi(strings.TrimSpace(lines[2])); err == nil && n > 0 {
			hw.Cores = n
		}
	}
	if vm, err := s.Run(ctx, "vm_stat"); err == nil {
		hw.RAMAvailMiB = ParseVMStat(string(vm))
	}
	// macOS's own figure of the memory it can give without pressure (memory_pressure's "free
	// percentage": free, and what it can reclaim or compress), above vm_stat's free+inactive
	// pages on a machine that has been up a while (57% against 30% of 16 GB on an M4 Air).
	if pct := MemoryLevel(ctx, s); pct > 0 && hw.RAMTotalMiB > 0 {
		hw.RAMAvailMiB = max(hw.RAMAvailMiB, hw.RAMTotalMiB*pct/100)
	}
	if hw.Arch == "amd64" {
		if f, err := s.Run(ctx, "sysctl", "-n", "machdep.cpu.leaf7_features"); err == nil {
			hw.AVX2 = strings.Contains(strings.ToUpper(string(f)), "AVX2")
		}
	}
	if p, err := s.Run(ctx, "sysctl", "-n", "hw.physicalcpu"); err == nil {
		if n, err := strconv.Atoi(strings.TrimSpace(string(p))); err == nil && n > 0 {
			hw.PhysicalCores = n
		}
	}
	hw.HybridCPU = IsHybridCPU(hw.CPUName)
	return nil
}

// AppleGPUMiB is what Metal lets one GPU wire on Apple silicon (its recommendedMaxWorkingSetSize):
// the iogpu.wired_limit_mb a person set, else macOS's default of two thirds of the RAM up to
// 36 GiB and three quarters above. llama.cpp's Metal backend reports the same total
// (--list-devices: "MTL0: Apple M4 (12288 MiB, ...)" with the limit at 12288).
func AppleGPUMiB(ramMiB, wiredLimitMiB int) int {
	if wiredLimitMiB > 0 {
		return min(wiredLimitMiB, ramMiB)
	}
	if ramMiB <= 36*1024 {
		return ramMiB * 2 / 3
	}
	return ramMiB * 3 / 4
}

// WiredLimitMiB reads iogpu.wired_limit_mb (0: unset or unreadable, macOS's default holds).
func WiredLimitMiB(ctx context.Context, s Sources) int {
	out, err := s.Run(ctx, "sysctl", "-n", "iogpu.wired_limit_mb")
	if err != nil {
		return 0
	}
	n, _ := strconv.Atoi(strings.TrimSpace(string(out)))
	return max(n, 0)
}

// MemoryLevel reads kern.memorystatus_level, the percent of memory macOS counts free (0: unreadable).
func MemoryLevel(ctx context.Context, s Sources) int {
	out, err := s.Run(ctx, "sysctl", "-n", "kern.memorystatus_level")
	if err != nil {
		return 0
	}
	n, _ := strconv.Atoi(strings.TrimSpace(string(out)))
	if n < 0 || n > 100 {
		return 0
	}
	return n
}

// PressureLevel reads kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical (0: unreadable).
func PressureLevel(ctx context.Context, s Sources) int {
	out, err := s.Run(ctx, "sysctl", "-n", "kern.memorystatus_vm_pressure_level")
	if err != nil {
		return 0
	}
	n, _ := strconv.Atoi(strings.TrimSpace(string(out)))
	return n
}

var vmPageSize = regexp.MustCompile(`page size of (\d+) bytes`)

// ParseVMStat returns free+inactive+speculative pages in MiB.
func ParseVMStat(s string) int {
	page := 4096
	if m := vmPageSize.FindStringSubmatch(s); m != nil {
		page, _ = strconv.Atoi(m[1])
	}
	pages := 0
	for _, line := range strings.Split(s, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		switch strings.TrimSpace(k) {
		case "Pages free", "Pages inactive", "Pages speculative":
			n, _ := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(v), "."))
			pages += n
		}
	}
	return int(int64(pages) * int64(page) / mib)
}

// ---- Windows ----

// windowsScript prints one compact JSON object describing the machine (see ParseWindowsInfo).
const windowsScript = `$ErrorActionPreference='SilentlyContinue';` +
	`$cs=Get-CimInstance Win32_ComputerSystem;$os=Get-CimInstance Win32_OperatingSystem;` +
	`$cpu=Get-CimInstance Win32_Processor|Select-Object -First 1;` +
	`$gp=@(Get-CimInstance Win32_VideoController|ForEach-Object{$n=$_.Name;$q=[int64]0;` +
	`Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11cd-be10-08002be10318}\0*'|` +
	`Where-Object{$_.DriverDesc -eq $n}|ForEach-Object{$v=[int64]$_.'HardwareInformation.qwMemorySize';if($v -gt $q){$q=$v}};` +
	`[pscustomobject]@{name=$n;adapter_ram=[int64]$_.AdapterRAM;qw=$q}});` +
	`[pscustomobject]@{cpu=$cpu.Name;cores=[int]$cpu.NumberOfLogicalProcessors;phys_cores=[int]$cpu.NumberOfCores;ram_total=[int64]$cs.TotalPhysicalMemory;` +
	`ram_free_kb=[int64]$os.FreePhysicalMemory;gpus=$gp}|ConvertTo-Json -Depth 4 -Compress`

type WindowsInfo struct {
	CPU       string          `json:"cpu"`
	Cores     int             `json:"cores"`
	PhysCores int             `json:"phys_cores"`
	RAMTotal  int64           `json:"ram_total"`
	RAMFreeKB int64           `json:"ram_free_kb"`
	GPUs      json.RawMessage `json:"gpus"` // array, or a single object in older PowerShell
}

type WindowsGPU struct {
	Name       string `json:"name"`
	AdapterRAM int64  `json:"adapter_ram"` // 32-bit capped by WMI (max ~4 GiB)
	QW         int64  `json:"qw"`          // HardwareInformation.qwMemorySize (true size)
}

func ParseWindowsInfo(b []byte) (WindowsInfo, []WindowsGPU, error) {
	var wi WindowsInfo
	if err := json.Unmarshal([]byte(strings.TrimPrefix(string(b), "\ufeff")), &wi); err != nil {
		return wi, nil, err
	}
	var gs []WindowsGPU
	raw := strings.TrimSpace(string(wi.GPUs))
	switch {
	case strings.HasPrefix(raw, "["):
		if err := json.Unmarshal(wi.GPUs, &gs); err != nil {
			return wi, nil, err
		}
	case strings.HasPrefix(raw, "{"):
		var g WindowsGPU
		if err := json.Unmarshal(wi.GPUs, &g); err != nil {
			return wi, nil, err
		}
		gs = []WindowsGPU{g}
	}
	return wi, gs, nil
}

func probeWindowsHost(ctx context.Context, s Sources, hw *Hardware) error {
	out, err := s.Run(ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", windowsScript)
	if err != nil {
		return err
	}
	wi, _, err := ParseWindowsInfo(out)
	if err != nil {
		return err
	}
	hw.CPUName = strings.TrimSpace(wi.CPU)
	if wi.Cores > 0 {
		hw.Cores = wi.Cores
	}
	if wi.PhysCores > 0 {
		hw.PhysicalCores = wi.PhysCores
	}
	hw.HybridCPU = IsHybridCPU(hw.CPUName)
	hw.RAMTotalMiB = int(wi.RAMTotal / mib)
	hw.RAMAvailMiB = int(wi.RAMFreeKB / 1024)
	hw.AVX2 = hw.Arch == "amd64" // every x86-64 gaming CPU of the last decade; llama.cpp also self-detects
	return nil
}

func windowsGPUs(ctx context.Context, s Sources, have []GPU) []GPU {
	out, err := s.Run(ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", windowsScript)
	if err != nil {
		return nil
	}
	_, ws, err := ParseWindowsInfo(out)
	if err != nil {
		return nil
	}
	return gpusFromWindows(ws, len(have) > 0)
}

func gpusFromWindows(ws []WindowsGPU, haveNvidia bool) []GPU {
	var gs []GPU
	for _, w := range ws {
		l := strings.ToLower(w.Name)
		var vendor string
		switch {
		case strings.Contains(l, "nvidia"):
			if haveNvidia {
				continue // nvidia-smi already described it, with live use
			}
			vendor = "nvidia"
		case strings.Contains(l, "amd") || strings.Contains(l, "radeon"):
			vendor = "amd"
		case strings.Contains(l, "intel"):
			vendor = "intel"
		case strings.Contains(l, "microsoft basic") || strings.Contains(l, "remote display") || l == "":
			continue
		default:
			vendor = "other"
		}
		b := w.QW
		if b <= 0 {
			b = w.AdapterRAM
		}
		gs = append(gs, GPU{Vendor: vendor, Name: strings.TrimSpace(w.Name), VRAMTotalMiB: int(b / mib), Source: "wmi"})
	}
	return gs
}
