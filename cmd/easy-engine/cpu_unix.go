//go:build !windows

package main

import "syscall"

// cpuNow is this process's CPU time so far (user and system, children included), in ms.
func cpuNow() float64 {
	var self, kids syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &self)
	syscall.Getrusage(syscall.RUSAGE_CHILDREN, &kids)
	ms := func(t syscall.Timeval) float64 { return float64(t.Sec)*1000 + float64(t.Usec)/1000 }
	return ms(self.Utime) + ms(self.Stime) + ms(kids.Utime) + ms(kids.Stime)
}
