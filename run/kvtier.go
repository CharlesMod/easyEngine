package run

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

const parkIndexFile = "park-index.json"

var (
	// parkFileRe matches engine-owned named context KV snapshot files (mindpark.go).
	parkFileRe = regexp.MustCompile(`^park-[0-9a-f]{16}\.bin$`)
	// seedFileRe matches engine-owned immutable seed KV snapshot files (mindpark.go).
	seedFileRe = regexp.MustCompile(`^seed-[0-9a-f]{16}\.bin$`)
	// mindSlotFileRe matches engine-owned per-mind slot save files (<model>-slot<N>.bin and
	// legacy <model>-<ctx>-<slot>.bin).
	mindSlotFileRe = regexp.MustCompile(`^[A-Za-z0-9._-]+-(slot[0-9]+|[0-9]+-[0-9]+)\.bin$`)
)

// isManagedSlotBin reports whether name is a safe, plain filename belonging to easyEngine's
// slot KV disk spill tier. It rejects path separators, traversal segments, hidden dotfiles,
// and arbitrary non-slot files (such as notes.txt or JSON indices).
func isManagedSlotBin(name string) bool {
	if name == "" || strings.HasPrefix(name, ".") {
		return false
	}
	if strings.ContainsAny(name, `/\`) || filepath.Base(name) != name {
		return false
	}
	return parkFileRe.MatchString(name) || seedFileRe.MatchString(name) || slotFileRe.MatchString(name) || mindSlotFileRe.MatchString(name)
}

// confineSlotPath verifies that name is a managed slot .bin file confined strictly inside
// real directory dir, and that any existing entry at the target path is a regular file (never
// a symlink or subdirectory).
func confineSlotPath(dir, name string) (string, bool) {
	if dir == "" || !realDir(dir) || !isManagedSlotBin(name) {
		return "", false
	}
	cleanDir := filepath.Clean(dir)
	full := filepath.Join(cleanDir, name)
	if filepath.Dir(full) != cleanDir {
		return "", false
	}
	if fi, err := os.Lstat(full); err == nil {
		if !fi.Mode().IsRegular() {
			return "", false
		}
	} else if !os.IsNotExist(err) {
		return "", false
	}
	return full, true
}

// safeRemoveSlotFile removes a single confined, regular, engine-owned slot .bin file inside dir
// and returns the number of bytes freed. Symlinks, directories, paths outside dir, and non-slot
// files are never touched.
func safeRemoveSlotFile(dir, name string) (int64, bool) {
	full, ok := confineSlotPath(dir, name)
	if !ok {
		return 0, false
	}
	fi, err := os.Lstat(full)
	if err != nil || !fi.Mode().IsRegular() {
		return 0, false
	}
	sz := fi.Size()
	if err := os.Remove(full); err != nil {
		return 0, false
	}
	return sz, true
}

type slotDiskEntry struct {
	name    string
	bytes   int64
	modTime time.Time
}

// EnforceSlotCacheDirBudget enforces bounded LRU eviction on engine-owned slot .bin files inside
// dir whenever total bytes exceed maxBytes (when > 0) or managed file count exceeds maxFiles
// (when > 0). Filenames in protect are counted toward the budget but never evicted. Symlinks,
// non-regular entries, and non-slot files (such as notes.txt or index.json) are never touched.
func EnforceSlotCacheDirBudget(dir string, maxBytes int64, maxFiles int, protect map[string]bool, logf func(string, ...any)) (evicted int, freedBytes int64) {
	if (maxBytes <= 0 && maxFiles <= 0) || !realDir(dir) {
		return 0, 0
	}
	ents, err := os.ReadDir(dir)
	if err != nil {
		return 0, 0
	}
	var totalBytes int64
	var totalFiles int
	var candidates []slotDiskEntry
	for _, e := range ents {
		name := e.Name()
		if !isManagedSlotBin(name) {
			continue
		}
		if e.IsDir() || e.Type()&os.ModeSymlink != 0 {
			continue
		}
		full, ok := confineSlotPath(dir, name)
		if !ok {
			continue
		}
		fi, err := os.Lstat(full)
		if err != nil || !fi.Mode().IsRegular() {
			continue
		}
		totalBytes += fi.Size()
		totalFiles++
		if !protect[name] {
			candidates = append(candidates, slotDiskEntry{
				name:    name,
				bytes:   fi.Size(),
				modTime: fi.ModTime(),
			})
		}
	}
	overBytes := maxBytes > 0 && totalBytes > maxBytes
	overFiles := maxFiles > 0 && totalFiles > maxFiles
	if !overBytes && !overFiles {
		return 0, 0
	}
	sort.Slice(candidates, func(i, j int) bool {
		if !candidates[i].modTime.Equal(candidates[j].modTime) {
			return candidates[i].modTime.Before(candidates[j].modTime)
		}
		return candidates[i].name < candidates[j].name
	})
	for _, c := range candidates {
		if (maxBytes <= 0 || totalBytes <= maxBytes) && (maxFiles <= 0 || totalFiles <= maxFiles) {
			break
		}
		if freed, ok := safeRemoveSlotFile(dir, c.name); ok {
			evicted++
			freedBytes += freed
			totalBytes -= freed
			totalFiles--
		}
	}
	if evicted > 0 && logf != nil {
		logf("kv-tier: evicted %d stale slot file(s) from %s (freed %.1f MiB)", evicted, filepath.Base(dir), float64(freedBytes)/(1<<20))
	}
	return evicted, freedBytes
}

// effectiveKVTierBudget returns the active disk spill budget (bytes, max files) and
// park-on-pressure setting from settings.json kv_tier, clamped by free disk headroom.
func (s *Supervisor) effectiveKVTierBudget(dir string) (enabled bool, maxBytes int64, maxFiles int, parkOnPressure bool) {
	kvt := s.KVTierSettings()
	if strings.EqualFold(strings.TrimSpace(kvt.Mode), "off") || kvt.SlotCacheMaxMiB <= 0 {
		return false, 0, 0, false
	}
	capBytes := int64(kvt.SlotCacheMaxMiB) << 20
	var freeMiB int
	var err error
	if s.cfg.DiskFree != nil {
		freeMiB, err = s.cfg.DiskFree(dir)
	} else {
		freeMiB, err = diskFree(dir)
	}
	if err == nil {
		const minHeadroomMiB = 4096
		if freeMiB <= minHeadroomMiB {
			return true, 0, kvt.SlotCacheMaxFiles, kvt.ParkOnPressure
		}
		availBytes := int64(freeMiB-minHeadroomMiB) * (1 << 20) / 2
		if availBytes < capBytes {
			capBytes = availBytes
		}
	}
	return true, capBytes, kvt.SlotCacheMaxFiles, kvt.ParkOnPressure
}
