package susfactor

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestLoadTokenizerDisablesTruncation is a regression for the bug where the
// bundled tokenizer.json truncated every prompt to 512 tokens before chunking,
// silently dropping long-prompt content. Model-gated: skips when
// SUSFACTOR_MODEL_DIR is unset.
func TestLoadTokenizerDisablesTruncation(t *testing.T) {
	dir := os.Getenv("SUSFACTOR_MODEL_DIR")
	if dir == "" {
		t.Skip("SUSFACTOR_MODEL_DIR unset; skipping truncation regression")
	}
	tk, bosID, eosID, err := loadTokenizerNoTruncation(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	defer tk.Close()
	if bosID == eosID {
		t.Fatalf("bosID and eosID must differ, got both = %d", bosID)
	}

	long := strings.Repeat("The quarterly business review covered revenue and churn. ", 150)
	ids, _ := tk.Encode(long, true)
	if len(ids) <= MaxContentTokens {
		t.Fatalf("truncation not disabled: got %d tokens (<= %d)", len(ids), MaxContentTokens)
	}
}

// TestLoadTokenizerDisablesPadding is a regression for the v2/v3 tokenizer.json
// exports that embed fixed padding (length 512). A short prompt must tokenize
// to its real length, not 512 tokens of <pad>. Self-contained: builds a minimal
// WordLevel tokenizer with the same truncation/padding directives.
func TestLoadTokenizerDisablesPadding(t *testing.T) {
	const doc = `{
		"version": "1.0",
		"truncation": {"direction": "Right", "max_length": 8, "strategy": "LongestFirst", "stride": 0},
		"padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
		"added_tokens": [
			{"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 4, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 5, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": null,
		"pre_tokenizer": {"type": "Whitespace"},
		"post_processor": null,
		"decoder": null,
		"model": {"type": "WordLevel", "vocab": {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "<s>": 4, "</s>": 5}, "unk_token": "[UNK]"}
	}`
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, []byte(doc), 0o600); err != nil {
		t.Fatal(err)
	}
	tk, _, _, err := loadTokenizerNoTruncation(path)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	defer tk.Close()

	ids, _ := tk.Encode("hello world", false)
	if len(ids) != 2 {
		t.Fatalf("padding not disabled: got %d tokens %v, want 2", len(ids), ids)
	}
}
