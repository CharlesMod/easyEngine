//go:build !linux && !windows && !darwin

package yield

import (
	"os/exec"
	"strconv"
	"strings"
)

// parentOf asks ps for pid's parent (other systems: no kernel table read here).
func parentOf(pid int) (int, bool) {
	b, err := exec.Command("ps", "-o", "ppid=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return 0, false
	}
	p, err := strconv.Atoi(strings.TrimSpace(string(b)))
	return p, err == nil
}
