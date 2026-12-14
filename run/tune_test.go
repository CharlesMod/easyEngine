package run

import (
	"testing"

	"github.com/CharlesMod/easyEngine/probe"
)

func TestTuneStoreRoundTrip(t *testing.T) {
	dir := t.TempDir()
	st := LoadTuneStore(dir)
	key := TuneKey{TopoFingerprint: "abcd1234ef567890", BackendTag: "cuda-linux-x64@b13171-easy5", ModelKey: "test.gguf"}
	if _, ok := st.Lookup(key); ok {
		t.Fatalf("expected empty store")
	}
	want := TuneEntry{
		Key:         key,
		SplitMode:   "layer",
		UBatch:      2048,
		MoECacheMiB: 256,
		PrefillTokS: 430.8,
		DecodeTokS:  35.0,
	}
	if err := st.Record(want); err != nil {
		t.Fatalf("Record: %v", err)
	}
	reloaded := LoadTuneStore(dir)
	got, ok := reloaded.Lookup(key)
	if !ok {
		t.Fatalf("reloaded Lookup missed key")
	}
	if got.SplitMode != "layer" || got.UBatch != 2048 || got.MoECacheMiB != 256 || got.DecodeTokS != 35.0 {
		t.Fatalf("reloaded mismatch: %+v", got)
	}
}

func TestAuditHardwareArbitraryFutureGPU(t *testing.T) {
	n0, n1 := 0, 1
	hw := probe.Hardware{
		OS:   "linux",
		Arch: "amd64",
		GPUs: []probe.GPU{
			{Index: 0, Vendor: "nvidia", Name: "Unknown Future HBM Card", ComputeCap: "13.0", VRAMTotalMiB: 32768, PeakBWGbps: 1600, PCIeGen: 3, PCIeWidth: 8, PCIeMaxGen: 3, PCIeMaxWidth: 16, NUMANode: &n0},
			{Index: 1, Vendor: "nvidia", Name: "Unknown Future HBM Card", ComputeCap: "13.0", VRAMTotalMiB: 32768, PeakBWGbps: 1600, PCIeGen: 3, PCIeWidth: 16, PCIeMaxGen: 3, PCIeMaxWidth: 16, NUMANode: &n1},
		},
	}
	a := AuditHardware(hw)
	if !a.Topology.CrossSocket || a.MoESplitMode != "layer" || a.DenseSplitMode != "tensor" {
		t.Fatalf("unexpected audit for cross-socket high-ratio HBM cards: %+v", a)
	}
	if a.UBatchMedium != 1024 || a.UBatchRoomy != 2048 {
		t.Fatalf("unexpected ubatch tiers: %+v", a)
	}
}
