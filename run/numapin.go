package run

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// A mind asked for NUMA is bound to its first card's node. numactl binds both the threads and
// the memory (--cpunodebind, --membind). Where numactl is not installed the server is still held
// to the card's own processors (/sys/bus/pci/devices/<bus id>/local_cpulist): by taskset when it
// is there, else by the engine itself (sched_setaffinity on the launching thread, which the child
// inherits). Without numactl memory is not bound; the kernel's first-touch policy lays it on the
// node of the pinned threads that first write it.

// numaPin is how a server is pinned: How is "numactl", "taskset", "affinity" or "" (not pinned).
type numaPin struct {
	How  string
	Node int
	CPUs string // the card's local_cpulist, as the kernel says it ("14-27,42-55")
	Bin  string // the program to launch (numactl, taskset, or the server itself)
	Args []string
	Note string // said in the mind's notes and the engine log
}

// planNUMAPin decides how to pin a server bin with args to node n, whose card's local CPUs are
// cpus ("" when unknown). look finds a program on the path (exec.LookPath).
func planNUMAPin(bin string, args []string, n int, cpus string, look func(string) (string, error)) numaPin {
	if nb, err := look("numactl"); err == nil {
		return numaPin{How: "numactl", Node: n, Bin: nb,
			Args: append([]string{fmt.Sprintf("--cpunodebind=%d", n), fmt.Sprintf("--membind=%d", n), bin}, args...),
			Note: fmt.Sprintf("numa: bound to node %d by numactl (threads and memory)", n)}
	}
	if _, err := parseCPUList(cpus); err != nil || cpus == "" {
		return numaPin{Node: -1, Bin: bin, Args: args,
			Note: "numa asked, but numactl is not installed and the card's local processors are unknown; not pinned"}
	}
	if tb, err := look("taskset"); err == nil {
		return numaPin{How: "taskset", Node: n, CPUs: cpus, Bin: tb,
			Args: append([]string{"-c", cpus, bin}, args...),
			Note: fmt.Sprintf("numa: numactl is not installed; pinned to node %d's processors %s by taskset (memory not bound)", n, cpus)}
	}
	return numaPin{How: "affinity", Node: n, CPUs: cpus, Bin: bin, Args: args,
		Note: fmt.Sprintf("numa: numactl and taskset are not installed; pinned to node %d's processors %s by sched_setaffinity (memory not bound)", n, cpus)}
}

// localCPUsOf is a PCI device's local processor list (Linux:
// /sys/bus/pci/devices/<bus id>/local_cpulist); "" where the machine does not say.
func localCPUsOf(pci string) string {
	if pci == "" {
		return ""
	}
	b, err := os.ReadFile(filepath.Join("/sys/bus/pci/devices", strings.ToLower(pci), "local_cpulist"))
	if err != nil {
		return ""
	}
	s := strings.TrimSpace(string(b))
	if _, err := parseCPUList(s); err != nil {
		return ""
	}
	return s
}

// parseCPUList reads the kernel's CPU list format ("0-13,28-41", "5", "0-3,8").
func parseCPUList(s string) ([]int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, fmt.Errorf("empty cpu list")
	}
	var out []int
	for _, part := range strings.Split(s, ",") {
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil || a < 0 {
			return nil, fmt.Errorf("bad cpu list %q", s)
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(hi); err != nil || b < a {
				return nil, fmt.Errorf("bad cpu list %q", s)
			}
		}
		if b-a > 1<<16 {
			return nil, fmt.Errorf("bad cpu list %q", s)
		}
		for c := a; c <= b; c++ {
			out = append(out, c)
		}
	}
	return out, nil
}
