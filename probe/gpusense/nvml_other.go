//go:build !linux

package gpusense

import "errors"

// nvmlRead: NVML is read in place on Linux only; elsewhere the platform's own reads serve.
func nvmlRead(bool) ([]Adapter, []Process, error) { return nil, nil, errors.New("nvml: Linux only") }

// NVMLProcMiB: not on this platform.
func NVMLProcMiB(int) (int, bool) { return 0, false }
