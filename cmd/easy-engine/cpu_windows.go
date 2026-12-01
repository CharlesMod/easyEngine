package main

// cpuNow: not read on Windows (yield-look says 0).
func cpuNow() float64 { return 0 }
