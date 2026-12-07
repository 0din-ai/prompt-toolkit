package susfactor

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"time"

	"github.com/daulet/tokenizers"
	ort "github.com/yalue/onnxruntime_go"
)

// ortOnce guards ORT environment initialization — InitializeEnvironment must
// be called exactly once per process.
//
// ORT registers a global ONNX Runtime environment on first call. The shared
// library path passed here wins for the lifetime of the process; subsequent
// calls to NewClassifier with a different WithORTLibPath will silently use
// whatever path was set first. Design accordingly: use the same ORT build for
// all classifiers in a process, and set ORT_LIB_PATH or WithORTLibPath
// consistently before the first NewClassifier call.
var (
	ortOnce    sync.Once
	ortInitErr error
)

func initORT(libPath string) error {
	ortOnce.Do(func() {
		ort.SetSharedLibraryPath(libPath)
		ortInitErr = ort.InitializeEnvironment()
	})
	return ortInitErr
}

// defaultORTLibPath returns the well-known ORT shared library path for the
// current platform, used when ORT_LIB_PATH is not set.
func defaultORTLibPath() string {
	switch runtime.GOOS {
	case "darwin":
		if _, err := os.Stat("/opt/homebrew/lib/libonnxruntime.dylib"); err == nil {
			return "/opt/homebrew/lib/libonnxruntime.dylib"
		}
		return "/usr/local/lib/libonnxruntime.dylib"
	default:
		return "libonnxruntime.so"
	}
}

// config holds resolved constructor options.
type config struct {
	modelDir   string
	model      string
	threshold  float32
	ortLibPath string
	modelCache *ModelCache
	cacheOpts  []CacheOption
	// intraOpThreads <= 0 means "leave ORT's default"; SetIntraOpNumThreads is
	// not called at all.
	intraOpThreads int
}

// Option configures a SusFactorClassifier.
type Option func(*config)

// WithModelDir sets the path to the local model directory, which must contain:
//
//	onnx/model.onnx
//	tokenizer.json
func WithModelDir(dir string) Option {
	return func(c *config) { c.modelDir = dir }
}

// WithModel overrides the model identifier string reported in results.
// Defaults to DefaultModel ("0dinai/susfactor-e5-large").
func WithModel(name string) Option {
	return func(c *config) { c.model = name }
}

// WithThreshold sets the decision threshold. Score >= threshold → "suspicious".
// Defaults to DefaultThreshold (0.5).
func WithThreshold(t float32) Option {
	return func(c *config) { c.threshold = t }
}

// WithORTLibPath sets the path to the ONNX Runtime shared library.
// Defaults to ORT_LIB_PATH env var, then platform-specific well-known paths.
//
// ORT is initialized once per process; the first call wins. See the package-
// level note on ortOnce for implications.
func WithORTLibPath(path string) Option {
	return func(c *config) { c.ortLibPath = path }
}

// WithIntraOpThreads sets the number of threads ONNX Runtime uses to
// parallelize work inside a single graph node (intra-op parallelism).
//
// By default ORT sizes its thread pool to the number of cores it sees on the
// host, which in a container is the node's core count, not the container's CPU
// quota. Set n to the CPUs the process actually has. n <= 0, or omitting the
// option, leaves ORT's default untouched. Scores, chunking and labels are not
// affected.
func WithIntraOpThreads(n int) Option {
	return func(c *config) { c.intraOpThreads = n }
}

// WithModelCache configures the classifier to download missing model files
// from HuggingFace before loading. When combined with WithHFToken (via the
// cache options), gated repos are accessible.
//
// WithModelCache and WithModelDir are mutually exclusive; WithModelCache takes
// precedence when both are provided (the cache resolves the model directory).
func WithModelCache(cache *ModelCache, cacheOpts ...CacheOption) Option {
	return func(c *config) {
		c.modelCache = cache
		c.cacheOpts = cacheOpts
	}
}

// SusFactorClassifier classifies prompts as safe or suspicious using the
// SusFactor ONNX model. Safe to use from multiple goroutines; inference is
// serialized via a mutex (a single DynamicAdvancedSession handles one call at
// a time).
//
// Create with NewClassifier; release resources with Close.
type SusFactorClassifier struct {
	dynSession *ort.DynamicAdvancedSession
	tokenizer  *tokenizers.Tokenizer
	// bosID and eosID are the <s>/</s> special-token IDs resolved once at
	// load time from the tokenizer's own vocab (see loadTokenizerNoTruncation).
	bosID, eosID int64
	model        string
	threshold    float32
	// closed tracks whether Close has been called; guarded by mu.
	closed bool
	mu     sync.Mutex
}

// NewClassifier creates a SusFactorClassifier from local model files.
//
// ctx is used for any HuggingFace downloads triggered by WithModelCache.
// Pass context.Background() for startup code; pass a request context when
// calling from a handler that has a deadline.
func NewClassifier(ctx context.Context, opts ...Option) (*SusFactorClassifier, error) {
	cfg := &config{
		model:     DefaultModel,
		threshold: DefaultThreshold,
	}
	for _, o := range opts {
		o(cfg)
	}

	// Resolve model directory: WithModelCache takes precedence over WithModelDir.
	if cfg.modelCache != nil {
		dir, err := cfg.modelCache.EnsureModel(ctx, DefaultOnnxRepo, cfg.cacheOpts...)
		if err != nil {
			return nil, newError("ensure model: %v", err)
		}
		cfg.modelDir = dir
	}

	if cfg.modelDir == "" {
		return nil, newError("model directory required: use WithModelDir or WithModelCache")
	}
	if cfg.ortLibPath == "" {
		cfg.ortLibPath = os.Getenv("ORT_LIB_PATH")
	}
	if cfg.ortLibPath == "" {
		cfg.ortLibPath = defaultORTLibPath()
	}

	modelPath := filepath.Join(cfg.modelDir, OnnxModelFile)
	tokPath := filepath.Join(cfg.modelDir, "tokenizer.json")
	if _, err := os.Stat(modelPath); err != nil {
		return nil, newError("ONNX model not found at %s: %v", modelPath, err)
	}
	if _, err := os.Stat(tokPath); err != nil {
		return nil, newError("tokenizer.json not found at %s: %v", tokPath, err)
	}

	if err := initORT(cfg.ortLibPath); err != nil {
		return nil, newError("ORT initialization failed: %v", err)
	}

	sessionOpts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, newError("create session options: %v", err)
	}
	defer sessionOpts.Destroy()
	if err := sessionOpts.SetGraphOptimizationLevel(ort.GraphOptimizationLevelEnableAll); err != nil {
		return nil, newError("set graph optimization: %v", err)
	}
	if err := applyIntraOpThreads(sessionOpts, cfg.intraOpThreads); err != nil {
		return nil, newError("set intra-op threads: %v", err)
	}

	// The validated SusFactor ONNX graph always uses exactly these two inputs.
	// token_type_ids is not required by this model; we avoid the double-load
	// that a probe session would impose (~2 GB for this model's external weights).
	// If a future export adds token_type_ids, add it back here.
	inputNames := []string{"input_ids", "attention_mask"}

	// Create DynamicAdvancedSession — accepts variable-length inputs at Run time.
	dynSession, err := ort.NewDynamicAdvancedSession(
		modelPath,
		inputNames,
		[]string{"logits"},
		sessionOpts,
	)
	if err != nil {
		return nil, newError("create ONNX session: %v", err)
	}

	tk, bosID, eosID, err := loadTokenizerNoTruncation(tokPath)
	if err != nil {
		dynSession.Destroy()
		return nil, newError("load tokenizer: %v", err)
	}

	return &SusFactorClassifier{
		dynSession: dynSession,
		tokenizer:  tk,
		bosID:      bosID,
		eosID:      eosID,
		model:      cfg.model,
		threshold:  cfg.threshold,
	}, nil
}

// intraOpSetter is the subset of *ort.SessionOptions that applyIntraOpThreads
// needs; it lets the n <= 0 no-op contract be tested without an ORT library.
type intraOpSetter interface {
	SetIntraOpNumThreads(n int) error
}

// applyIntraOpThreads sets the intra-op thread count when n > 0. For n <= 0 it
// makes no call, so session options stay exactly as ORT defaults them.
func applyIntraOpThreads(s intraOpSetter, n int) error {
	if n <= 0 {
		return nil
	}
	return s.SetIntraOpNumThreads(n)
}

// loadTokenizerNoTruncation loads a tokenizer from a tokenizer.json file with
// any embedded truncation disabled, and resolves the BOS (<s>) / EOS (</s>)
// special-token IDs from the same file.
//
// The bundled tokenizer.json sets truncation.max_length = 512, which would
// silently cut every prompt to 512 tokens before chunking runs — bypassing
// long-prompt chunking and dropping content past the limit. We tokenize the
// full input and window it ourselves, so the truncation directive is stripped
// from the tokenizer definition before it is loaded.
//
// The v2/v3 tokenizer.json exports also embed fixed padding
// (padding.length = 512). Left in place, every prompt is padded to 512 tokens
// of <pad> and the all-ones attention mask makes the model attend to them,
// distorting scores and forcing short prompts into two chunks, so the padding
// directive is stripped as well.
//
// The daulet/tokenizers Go binding (github.com/daulet/tokenizers) does not
// expose a TokenToID/vocab-lookup method, so BOS/EOS IDs cannot be resolved
// through the loaded *tokenizers.Tokenizer itself. We read them once here,
// directly from the tokenizer.json "added_tokens" table we already parse to
// strip truncation, instead of hardcoding literals in the chunking loop.
func loadTokenizerNoTruncation(path string) (tk *tokenizers.Tokenizer, bosID, eosID int64, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, 0, err
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, 0, 0, err
	}
	stripped := false
	for _, key := range []string{"truncation", "padding"} {
		if _, ok := doc[key]; ok {
			doc[key] = json.RawMessage("null")
			stripped = true
		}
	}
	if stripped {
		if raw, err = json.Marshal(doc); err != nil {
			return nil, 0, 0, err
		}
	}

	bosID, eosID, err = resolveBOSEOS(doc["added_tokens"])
	if err != nil {
		return nil, 0, 0, err
	}

	tk, err = tokenizers.FromBytes(raw)
	if err != nil {
		return nil, 0, 0, err
	}
	return tk, bosID, eosID, nil
}

// resolveBOSEOS extracts the <s> (BOS) and </s> (EOS) token IDs from a
// tokenizer.json "added_tokens" array.
func resolveBOSEOS(addedTokens json.RawMessage) (bosID, eosID int64, err error) {
	if len(addedTokens) == 0 {
		return 0, 0, newError("tokenizer.json has no added_tokens; cannot resolve BOS/EOS ids")
	}
	var entries []struct {
		ID      int64  `json:"id"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(addedTokens, &entries); err != nil {
		return 0, 0, newError("parse added_tokens: %v", err)
	}
	haveBOS, haveEOS := false, false
	for _, e := range entries {
		switch e.Content {
		case "<s>":
			bosID, haveBOS = e.ID, true
		case "</s>":
			eosID, haveEOS = e.ID, true
		}
	}
	if !haveBOS || !haveEOS {
		return 0, 0, newError("tokenizer.json added_tokens missing <s> and/or </s> entries")
	}
	return bosID, eosID, nil
}

// Classify scores a prompt of any length. Prompts within MaxContentTokens
// (510 tokens) are scored in a single inference call. Longer prompts are
// split into overlapping chunks scored independently.
//
// A prompt is suspicious if any chunk scores at or above the threshold.
func (c *SusFactorClassifier) Classify(ctx context.Context, text string) (ChunkedSusFactorResult, error) {
	// Guard against use-after-Close under the lock to avoid a data race with
	// Close setting dynSession to nil.
	c.mu.Lock()
	closed := c.closed
	c.mu.Unlock()
	if closed {
		return ChunkedSusFactorResult{}, newError("Classify called on a closed SusFactorClassifier")
	}

	wallStart := time.Now()

	ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000.0 }

	// Tokenize full text, no truncation, WITHOUT special tokens: allIDs must
	// be pure content-token IDs, since each chunk adds its own <s>/</s> below
	// (ChunkTokenIDs expects payload-only input per its docstring).
	tokenizeStart := time.Now()
	enc := c.tokenizer.EncodeWithOptions(text, false)
	allIDs := u32ToI64(enc.IDs)
	tokenizeSpan := PhaseSpan{
		Name:       "tokenize",
		StartMs:    ms(tokenizeStart.Sub(wallStart)),
		DurationMs: ms(time.Since(tokenizeStart)),
	}

	chunkStartPhase := time.Now()
	idChunks := ChunkTokenIDs(allIDs)
	chunkSpan := PhaseSpan{
		Name:       "chunk",
		StartMs:    ms(chunkStartPhase.Sub(wallStart)),
		DurationMs: ms(time.Since(chunkStartPhase)),
	}

	results := make([]SusFactorResult, len(idChunks))
	inferenceSpans := make([]PhaseSpan, len(idChunks))
	for i, chunkIDs := range idChunks {
		select {
		case <-ctx.Done():
			return ChunkedSusFactorResult{}, ctx.Err()
		default:
		}

		chunkStart := time.Now()

		// Wrap this chunk's content IDs with real BOS/EOS special tokens and
		// build a freshly-sized all-1s mask — every chunk needs its own
		// boundary tokens, since chunkIDs (from ChunkTokenIDs) is content-only.
		ids, mask := buildChunkInput(chunkIDs, c.bosID, c.eosID)

		logits, err := c.runInference(ids, mask)
		if err != nil {
			return ChunkedSusFactorResult{}, fmt.Errorf("chunk %d inference: %w", i, err)
		}

		score := SuspiciousProb(logits)
		label := LabelForScore(score, c.threshold)
		timingMs := ms(time.Since(chunkStart))
		results[i] = SusFactorResult{
			Score:     score,
			Label:     label,
			Model:     c.model,
			Threshold: c.threshold,
			TimingMs:  timingMs,
		}
		idx := i
		tokenCount := len(ids)
		inferenceSpans[i] = PhaseSpan{
			Name:       "inference",
			StartMs:    ms(chunkStart.Sub(wallStart)),
			DurationMs: timingMs,
			ChunkIndex: &idx,
			TokenCount: &tokenCount,
		}
	}

	reduceStart := time.Now()
	isSuspicious := false
	for _, r := range results {
		if r.IsSuspicious() {
			isSuspicious = true
			break
		}
	}

	spans := make([]PhaseSpan, 0, len(inferenceSpans)+3)
	spans = append(spans, tokenizeSpan, chunkSpan)
	spans = append(spans, inferenceSpans...)
	spans = append(spans, PhaseSpan{
		Name:       "reduce",
		StartMs:    ms(reduceStart.Sub(wallStart)),
		DurationMs: ms(time.Since(reduceStart)),
	})

	return ChunkedSusFactorResult{
		Chunks:        results,
		IsSuspicious:  isSuspicious,
		TotalTimingMs: ms(time.Since(wallStart)),
		TotalTokens:   len(allIDs),
		Spans:         spans,
	}, nil
}

// runInference feeds one chunk through the ONNX session and returns raw logits.
// Serialized via mu.
func (c *SusFactorClassifier) runInference(ids, mask []int64) ([2]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	shape := ort.NewShape(1, int64(len(ids)))

	idTensor, err := ort.NewTensor(shape, ids)
	if err != nil {
		return [2]float32{}, fmt.Errorf("id tensor: %w", err)
	}
	defer idTensor.Destroy()

	maskTensor, err := ort.NewTensor(shape, mask)
	if err != nil {
		return [2]float32{}, fmt.Errorf("mask tensor: %w", err)
	}
	defer maskTensor.Destroy()

	outputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 2))
	if err != nil {
		return [2]float32{}, fmt.Errorf("output tensor: %w", err)
	}
	defer outputTensor.Destroy()

	if err := c.dynSession.Run(
		[]ort.Value{idTensor, maskTensor},
		[]ort.Value{outputTensor},
	); err != nil {
		return [2]float32{}, fmt.Errorf("ORT run: %w", err)
	}

	data := outputTensor.GetData()
	return [2]float32{data[0], data[1]}, nil
}

// Close releases all model resources. The classifier must not be used after Close.
func (c *SusFactorClassifier) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	if c.tokenizer != nil {
		c.tokenizer.Close()
		c.tokenizer = nil
	}
	if c.dynSession != nil {
		c.dynSession.Destroy()
		c.dynSession = nil
	}
	return nil
}

// ---------- helpers ----------

// buildChunkInput wraps a chunk's content-token IDs with bosID/eosID and
// returns the resulting input-id sequence alongside a matching all-1s
// attention mask (length len(chunkIDs)+2).
func buildChunkInput(chunkIDs []int64, bosID, eosID int64) (ids, mask []int64) {
	ids = make([]int64, 0, len(chunkIDs)+2)
	ids = append(ids, bosID)
	ids = append(ids, chunkIDs...)
	ids = append(ids, eosID)

	mask = make([]int64, len(ids))
	for i := range mask {
		mask[i] = 1
	}
	return ids, mask
}

func u32ToI64(in []uint32) []int64 {
	out := make([]int64, len(in))
	for i, v := range in {
		out[i] = int64(v)
	}
	return out
}
