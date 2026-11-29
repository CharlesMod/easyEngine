package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"time"

	"github.com/CharlesMod/easyEngine/probe"
	"github.com/CharlesMod/easyEngine/probe/gpusense"
	"github.com/CharlesMod/easyEngine/yield"
)

// cmdYieldLook prints once, as JSON, what the yield's OS layer sees on this machine: the
// adapters, the per-process rows, the processes holding the GPU open, and whether Under works.
func cmdYieldLook() int {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	src := probe.OSSources{}
	pic := gpusense.Sense(ctx, src, nil, 0)
	procs, psrc := gpusense.Procs(ctx, src, pic.Adapters)
	o := yield.NewOS()
	defer o.Close()
	openers := map[int]string{}
	for pid, name := range o.Openers(func(int) bool { return false }) {
		openers[pid] = name
	}
	self := os.Getpid()
	under := map[string]bool{"self_under_parent": o.Under(self, os.Getppid())}
	child := exec.Command("true")
	if runtime.GOOS == "windows" {
		child = exec.Command("cmd", "/c", "exit")
	}
	if err := child.Start(); err == nil {
		under["child_under_self"] = o.Under(child.Process.Pid, self)
		child.Wait()
	}
	out := map[string]any{
		"os": runtime.GOOS, "arch": runtime.GOARCH,
		"adapters": pic.Adapters, "adapter_sources": pic.Sources,
		"procs": procs, "procs_sources": psrc,
		"openers": openers, "under": under,
	}
	b, _ := json.MarshalIndent(out, "", "  ")
	fmt.Println(string(b))
	return 0
}
