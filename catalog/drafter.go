package catalog

import (
	"fmt"
	"strings"
)

// Drafter describes an optional speculative-decoding drafter model paired with a catalog model
// (for example a DFlash / DFlash2 block-diffusion drafter, DSpark, Eagle3, or external MTP/small
// draft GGUF passed to llama-server via --spec-draft-model).
type Drafter struct {
	// Type is the llama-server --spec-type value (draft-dflash2, draft-dflash, draft-dspark,
	// draft-eagle3, draft-mtp, draft-simple).
	Type   string `json:"type"`
	File   string `json:"file"`             // local file name in the models directory (plain name)
	URL    string `json:"url,omitempty"`    // pinned download URL; empty: import-only
	SHA256 string `json:"sha256,omitempty"` // SHA-256 of the whole file (required when URL is set)
	Size   int64  `json:"size,omitempty"`   // bytes
	// LoadMiB is an optional measured or nominal VRAM overhead in MiB used before the GGUF file is
	// present on disk; 0 derives the estimate from Size or the local GGUF header.
	LoadMiB int `json:"load_mib,omitempty"`
	// DefaultMax is the recommended --spec-draft-n-max value for this drafter (e.g. 8 or 16);
	// 0 leaves llama-server's own default or the drafter header's block_size.
	DefaultMax int `json:"default_max,omitempty"`
}

// ValidDraftType reports whether t is a supported draft-* --spec-type value.
func ValidDraftType(t string) bool {
	switch strings.ToLower(strings.TrimSpace(t)) {
	case "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dspark", "draft-dflash2":
		return true
	}
	return false
}

// IsBlockDiffusionDraft reports whether t is a block-diffusion drafter type
// (draft-dflash, draft-dflash2, or draft-dspark).
func IsBlockDiffusionDraft(t string) bool {
	switch strings.ToLower(strings.TrimSpace(t)) {
	case "draft-dflash", "draft-dflash2", "draft-dspark":
		return true
	}
	return false
}

// NeedsExternalDraft reports whether spec type t requires an external --spec-draft-model file.
// draft-mtp may use an embedded MTP head inside the target GGUF, so it returns false here.
func NeedsExternalDraft(t string) bool {
	switch strings.ToLower(strings.TrimSpace(t)) {
	case "draft-dflash", "draft-dflash2", "draft-dspark", "draft-eagle3", "draft-simple":
		return true
	}
	return false
}

func checkDrafter(m Model) error {
	d := m.Drafter
	if d == nil {
		return nil
	}
	if !ValidDraftType(d.Type) {
		return fmt.Errorf("model %q: unsupported drafter type %q", m.ID, d.Type)
	}
	if err := checkName("drafter file", d.File); err != nil {
		return fmt.Errorf("model %q: %w", m.ID, err)
	}
	if strings.HasSuffix(d.File, ".part") {
		return fmt.Errorf("model %q: drafter file %q is a partial download's name", m.ID, d.File)
	}
	if d.File == m.File {
		return fmt.Errorf("model %q: drafter file is the model file", m.ID)
	}
	if m.Projector != nil && d.File == m.Projector.File {
		return fmt.Errorf("model %q: drafter file is the projector file", m.ID)
	}
	if err := checkDownload("drafter of model", m.ID, d.URL, d.SHA256, d.Size); err != nil {
		return err
	}
	if d.LoadMiB < 0 {
		return fmt.Errorf("model %q: drafter load_mib must not be negative", m.ID)
	}
	if d.DefaultMax < 0 || d.DefaultMax > 128 {
		return fmt.Errorf("model %q: drafter default_max %d must be in 0..128", m.ID, d.DefaultMax)
	}
	return nil
}

// DrafterFor returns the catalog model whose paired drafter file is name.
func (c *Catalog) DrafterFor(name string) (Model, bool) {
	for _, m := range c.Models {
		if m.Drafter != nil && m.Drafter.File == name {
			return m, true
		}
	}
	return Model{}, false
}
