package probe

import (
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

var (
	reCoreUltra   = regexp.MustCompile(`(?i)\bcore(?:\(tm\))?\s+ultra\b`)
	reIntelHybrid = regexp.MustCompile(`(?i)\bi[579]-1[234]\d{2,3}[a-z0-9]*\b`)
	reCPUIndex    = regexp.MustCompile(`/cpu(\d+)/`)
)

// IsHybridCPU reports whether a CPU brand string matches a known Intel hybrid P+E core
// generation (12th-14th gen Core i5/i7/i9 or Core Ultra), where spilling ggml compute threads
// onto slower E-cores causes thread-barrier stalls.
func IsHybridCPU(cpuName string) bool {
	if cpuName == "" {
		return false
	}
	return reCoreUltra.MatchString(cpuName) || reIntelHybrid.MatchString(cpuName)
}

// ParseCPUList parses a Linux sysfs CPU list such as "0-7,16-23" or "0,2,4-5" into sorted
// unique logical CPU indices.
func ParseCPUList(s string) []int {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	seen := map[int]bool{}
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if loStr, hiStr, ok := strings.Cut(part, "-"); ok {
			lo, err1 := strconv.Atoi(strings.TrimSpace(loStr))
			hi, err2 := strconv.Atoi(strings.TrimSpace(hiStr))
			if err1 != nil || err2 != nil || lo < 0 || hi < lo || hi-lo > 4096 {
				continue
			}
			for id := lo; id <= hi; id++ {
				if !seen[id] {
					seen[id] = true
					out = append(out, id)
				}
			}
			continue
		}
		id, err := strconv.Atoi(part)
		if err != nil || id < 0 {
			continue
		}
		if !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	sort.Ints(out)
	return out
}

// probeLinuxCPUTopology fills PhysicalCores, L3Cores (for symmetric multi-CCD CPUs), and
// HybridCPU from Linux sysfs topology/cache files with a /proc/cpuinfo fallback.
func probeLinuxCPUTopology(s Sources, hw *Hardware, cpuinfoText string) {
	hw.HybridCPU = IsHybridCPU(hw.CPUName)
	if p, err1 := s.ReadFile("/sys/devices/cpu_core/cpus"); err1 == nil && strings.TrimSpace(string(p)) != "" {
		if e, err2 := s.ReadFile("/sys/devices/cpu_atom/cpus"); err2 == nil && strings.TrimSpace(string(e)) != "" {
			hw.HybridCPU = true
		}
	}

	physOf := map[int]string{}
	distinctPhys := map[string]bool{}
	if coreFiles, err := s.Glob("/sys/devices/system/cpu/cpu*/topology/core_id"); err == nil && len(coreFiles) > 0 {
		sort.Strings(coreFiles)
		for _, cf := range coreFiles {
			m := reCPUIndex.FindStringSubmatch(cf)
			if m == nil {
				continue
			}
			cpuID, err := strconv.Atoi(m[1])
			if err != nil {
				continue
			}
			cb, err := s.ReadFile(cf)
			if err != nil {
				continue
			}
			coreID := strings.TrimSpace(string(cb))
			if coreID == "" {
				continue
			}
			pkgID := "0"
			if pb, err := s.ReadFile(filepath.Dir(cf) + "/physical_package_id"); err == nil {
				if v := strings.TrimSpace(string(pb)); v != "" {
					pkgID = v
				}
			}
			key := pkgID + "/" + coreID
			physOf[cpuID] = key
			distinctPhys[key] = true
		}
	}
	if len(distinctPhys) > 0 {
		hw.PhysicalCores = len(distinctPhys)
	} else if n := parseCPUInfoPhysicalCores(cpuinfoText); n > 0 {
		hw.PhysicalCores = n
	}

	if hw.HybridCPU {
		return
	}

	// Detect symmetric multi-domain L3 cache topology (e.g. dual-CCD Ryzen 9, EPYC, multi-socket Xeon).
	levelFiles, err := s.Glob("/sys/devices/system/cpu/cpu*/cache/index*/level")
	if err != nil || len(levelFiles) == 0 {
		return
	}
	sort.Strings(levelFiles)
	domains := map[string]int{}
	for _, lf := range levelFiles {
		if !reCPUIndex.MatchString(lf) {
			continue
		}
		lb, err := s.ReadFile(lf)
		if err != nil || strings.TrimSpace(string(lb)) != "3" {
			continue
		}
		sb, err := s.ReadFile(filepath.Dir(lf) + "/shared_cpu_list")
		if err != nil {
			continue
		}
		ids := ParseCPUList(string(sb))
		if len(ids) == 0 {
			continue
		}
		pSet := map[string]bool{}
		var pKeys []string
		for _, id := range ids {
			k, ok := physOf[id]
			if !ok {
				k = "cpu/" + strconv.Itoa(id)
			}
			if !pSet[k] {
				pSet[k] = true
				pKeys = append(pKeys, k)
			}
		}
		sort.Strings(pKeys)
		domains[strings.Join(pKeys, ",")] = len(pKeys)
	}
	if len(domains) <= 1 {
		return
	}
	common := 0
	for _, sz := range domains {
		if sz < 2 {
			return
		}
		if common == 0 {
			common = sz
		} else if sz != common {
			return // asymmetric domains: do not claim a uniform L3 CCD size
		}
	}
	if common >= 2 {
		hw.L3Cores = common
	}
}

func parseCPUInfoPhysicalCores(s string) int {
	pairs := map[string]bool{}
	var pkg, core string
	sawPair := false
	flush := func() {
		if core != "" {
			if pkg == "" {
				pkg = "0"
			}
			pairs[pkg+"/"+core] = true
			sawPair = true
		}
		pkg, core = "", ""
	}
	for _, line := range strings.Split(s, "\n") {
		if strings.TrimSpace(line) == "" {
			flush()
			continue
		}
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		switch k {
		case "physical id":
			pkg = v
		case "core id":
			core = v
		}
	}
	flush()
	if sawPair {
		return len(pairs)
	}
	return 0
}
