package run

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/CharlesMod/easyEngine/catalog"
	"github.com/CharlesMod/easyEngine/plan"
)

// ImportBuild puts a llama-server built on this machine in place as the build id@tag (for a
// machine whose release build is not downloaded: a Mac building llama.cpp with Metal from
// source), as an install would: copied to backends/<id>@<tag>/llama-server with the file's own
// sha256 in .unpacked, smoke-tested (--version, --list-devices naming its accelerator) and marked
// .installed, then selected and saved. A static build is one file; a build with shared
// libraries is given as its folder (every file beside llama-server is copied flat).
func (s *Supervisor) ImportBuild(ctx context.Context, src, id, tag string) (catalog.Asset, error) {
	if id == "" || tag == "" {
		return catalog.Asset{}, errors.New("import-build needs --id and --tag")
	}
	fi, err := os.Stat(src)
	if err != nil {
		return catalog.Asset{}, err
	}
	bin, from := src, ""
	if fi.IsDir() {
		from = src
		if bin = findServer(src); bin == "" {
			return catalog.Asset{}, errors.New("no llama-server in " + src)
		}
	}
	sha, err := fileSHA256(bin)
	if err != nil {
		return catalog.Asset{}, err
	}
	a := catalog.Asset{ID: id, Tag: tag, SHA256: sha, Accel: plan.AccelOf(id), Patched: catalog.PatchedTag(tag)}
	s.buildMu.Lock()
	defer s.buildMu.Unlock()
	dir := backendDir(s.dir, id, tag)
	if !buildUnpacked(s.dir, id, tag, sha) {
		os.RemoveAll(dir) // only a path we build under our own data dir
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return a, err
		}
		if from != "" {
			err = copyFlat(filepath.Dir(bin), dir)
		} else {
			err = copyFile(bin, filepath.Join(dir, "llama-server"))
		}
		if err != nil {
			return a, err
		}
		os.Chmod(filepath.Join(dir, "llama-server"), 0o755)
		if err := os.WriteFile(filepath.Join(dir, ".unpacked"), []byte(sha), 0o644); err != nil {
			return a, err
		}
	}
	// .imported: the build was made here, so the engine never moves it to the catalog's pin
	// (a download of a release build is what this machine's owner chose against)
	if err := os.WriteFile(filepath.Join(dir, ".imported"), []byte(src+"\n"), 0o644); err != nil {
		return a, err
	}
	if err := s.verifyBuild(ctx, a); err != nil {
		return a, fmt.Errorf("smoke test: %w", err)
	}
	s.mu.Lock()
	s.selectBuildLocked(a)
	s.mu.Unlock()
	s.save()
	return a, nil
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o755)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// imported reports whether build id@tag was put in place by ImportBuild.
func imported(dataDir, id, tag string) bool {
	_, err := os.Stat(filepath.Join(backendDir(dataDir, id, tag), ".imported"))
	return err == nil
}
