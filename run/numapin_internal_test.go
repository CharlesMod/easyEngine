package run

import (
	"errors"
	"os/exec"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

func TestParseCPUList(t *testing.T) {
	got, err := parseCPUList("14-16,42,44-45\n")
	if err != nil || !reflect.DeepEqual(got, []int{14, 15, 16, 42, 44, 45}) {
		t.Fatalf("got %v, %v", got, err)
	}
	for _, bad := range []string{"", "a", "3-1", "1-", "-2", "1,,2"} {
		if _, err := parseCPUList(bad); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}

func lookOnly(names ...string) func(string) (string, error) {
	return func(n string) (string, error) {
		for _, m := range names {
			if m == n {
				return "/usr/bin/" + n, nil
			}
		}
		return "", errors.New("not found")
	}
}

func TestPlanNUMAPinPrefersNumactlThenTasksetThenAffinity(t *testing.T) {
	args := []string{"-m", "x.gguf"}
	p := planNUMAPin("/b/llama-server", args, 1, "14-27,42-55", lookOnly("numactl", "taskset"))
	if p.How != "numactl" || p.Bin != "/usr/bin/numactl" || p.Node != 1 ||
		!reflect.DeepEqual(p.Args, []string{"--cpunodebind=1", "--membind=1", "/b/llama-server", "-m", "x.gguf"}) {
		t.Fatalf("numactl: %+v", p)
	}
	p = planNUMAPin("/b/llama-server", args, 1, "14-27,42-55", lookOnly("taskset"))
	if p.How != "taskset" || p.Bin != "/usr/bin/taskset" ||
		!reflect.DeepEqual(p.Args, []string{"-c", "14-27,42-55", "/b/llama-server", "-m", "x.gguf"}) ||
		!strings.Contains(p.Note, "taskset") {
		t.Fatalf("taskset: %+v", p)
	}
	p = planNUMAPin("/b/llama-server", args, 1, "14-27,42-55", lookOnly())
	if p.How != "affinity" || p.Bin != "/b/llama-server" || !reflect.DeepEqual(p.Args, args) ||
		p.CPUs != "14-27,42-55" || !strings.Contains(p.Note, "sched_setaffinity") {
		t.Fatalf("affinity: %+v", p)
	}
	p = planNUMAPin("/b/llama-server", args, 1, "", lookOnly("taskset"))
	if p.How != "" || p.Node != -1 || p.Bin != "/b/llama-server" || !strings.Contains(p.Note, "not pinned") {
		t.Fatalf("unknown cpus: %+v", p)
	}
}

func TestWithAffinityPinsTheChild(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("linux only")
	}
	var out []byte
	pinned, err := withAffinity("0", func() (e error) {
		out, e = exec.Command("grep", "Cpus_allowed_list", "/proc/self/status").Output()
		return e
	})
	if err != nil {
		t.Fatal(err)
	}
	if !pinned {
		t.Skip("cpu 0 is not in this process's allowed set")
	}
	if got := strings.TrimSpace(strings.TrimPrefix(string(out), "Cpus_allowed_list:")); got != "0" {
		t.Fatalf("child allowed list %q, want 0", got)
	}
}
