package run

import (
	"runtime"

	"golang.org/x/sys/unix"
)

// withAffinity runs start (a process launch) on an OS thread of its own held to cpus, so the
// child it forks inherits that affinity from its first instruction (no window in which the
// server's threads run elsewhere). The thread is never given back to the scheduler: the goroutine
// ends locked, and the runtime retires the thread with it. pinned is false when the affinity
// could not be set; start runs all the same.
func withAffinity(cpus string, start func() error) (pinned bool, err error) {
	list, err := parseCPUList(cpus)
	if err != nil {
		return false, start()
	}
	var set unix.CPUSet
	set.Zero()
	for _, c := range list {
		set.Set(c)
	}
	ok := make(chan bool, 1)
	done := make(chan error, 1)
	go func() {
		runtime.LockOSThread() // not unlocked: the thread is retired with the goroutine
		ok <- unix.SchedSetaffinity(0, &set) == nil
		done <- start()
	}()
	return <-ok, <-done
}
