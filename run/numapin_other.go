//go:build !linux

package run

// withAffinity: NUMA pinning is read from Linux's sysfs only; elsewhere start runs as it is.
func withAffinity(cpus string, start func() error) (pinned bool, err error) { return false, start() }
