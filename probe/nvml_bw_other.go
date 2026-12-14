//go:build !linux

package probe

type nvmlMemSpec struct {
	BusWidthBits   int
	MaxMemClockMHz int
}

func nvmlMemorySpecs() []nvmlMemSpec { return nil }
