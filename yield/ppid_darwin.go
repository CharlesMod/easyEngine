package yield

import "golang.org/x/sys/unix"

// parentOf reads pid's parent from the kernel's process table (sysctl kern.proc.pid), with no
// process started: Under is asked for each GPU client on every reading.
func parentOf(pid int) (int, bool) {
	k, err := unix.SysctlKinfoProc("kern.proc.pid", pid)
	if err != nil {
		return 0, false
	}
	return int(k.Eproc.Ppid), true
}
