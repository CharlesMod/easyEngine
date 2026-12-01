package testkit

import "os"

// The tests fake the cards at nvidia-smi (InstallFake). The engine reads NVML in its own process
// first, and on a machine with an NVIDIA driver that reads the host's real cards past the fake, so
// every test binary that uses the kit keeps NVML off. Set before any test runs: NVML opens once a process.
func init() { os.Setenv("EASY_ENGINE_NO_NVML", "1") }
