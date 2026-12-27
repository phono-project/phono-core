#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/module/module.h>

#include "context/context.hpp"
#include "engine/memory.hpp"
#include "context/kv_cache.hpp"
#include "core/pinyin_normalizer.hpp"
#include "core/config.hpp"
#include "core/tokenizer.hpp"
#include "engine/pinyin_segmenter.hpp"

namespace phono::engine {

enum class InferenceError {
    Ok = 0,
    InvalidArgument,
    ContextLimitExceeded,
    PinyinLimitExceeded,
    InvalidPinyin,
    NoCandidates,
    Cancelled,
    ModelError,
};

const char* inference_error_name(InferenceError error);

// Cooperative cancellation callback. `generate` polls this between model
// steps; returning true aborts generation. `user_data` is an opaque context
// pointer passed through unchanged (a thread-safe flag, a signal-handler
// flag, ...). A null callback means cancellation is never requested.
using CancellationFn = bool (*)(void* user_data);

struct BeamResult {
    double score = 0.0;
    std::vector<int32_t> pred_ids; // Chinese-vocabulary ids.
    std::string decoded;
};

struct GenerateResult {
    InferenceError error = InferenceError::Ok;
    std::vector<BeamResult> beams;
    int32_t current_seqlen = 0;
    int32_t history_seqlen = 0;

    bool ok() const { return error == InferenceError::Ok; }
};

struct InvalidPinyinRange {
    size_t begin = 0; // half-open byte range in the original input
    size_t end = 0;
    std::string text;
    std::string replacement;
};

struct PinyinSegmentationResult {
    InferenceError error = InferenceError::Ok;
    std::string input;
    // Canonical scorer input after configured character normalization and
    // separator removal, before invalid characters are handled.
    std::string canonical_input;
    // Guaranteed tokenizer-valid concatenation on success. In safe mode this
    // excludes invalid characters, or includes their per-character repairs.
    std::string normalized_input;
    std::string strategy; // "scorer_viterbi" or "checked_fmm"
    std::vector<std::string> segments;
    std::vector<InvalidPinyinRange> invalid_ranges;
    std::vector<core::PinyinNormalizationEvent> normalization_events;

    bool ok() const { return error == InferenceError::Ok; }
};

class InferenceEngine {
  public:
    explicit InferenceEngine(const std::string& package_root, core::EngineConfig engine_config = {});
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    const core::ModelPackageConfig& config() const { return config_; }
    const core::Tokenizer& tokenizer() const { return tokenizer_; }
    const core::EngineConfig& engine_config() const { return engine_config_; }
    bool smart_segmenter_available() const { return segmenter_ != nullptr; }
    const std::vector<std::string>& diagnostics() const { return diagnostics_; }

    // Stable high-level segmentation entry point. It automatically uses the
    // scorer-backed DAG decoder when the package provides one and the input
    // meets its minimum length, otherwise checked FMM is used.
    PinyinSegmentationResult segment_pinyin(const std::string& input) const;

    auto resources() const { return resources_; }
    size_t dictionary_size() const { return memory_.size(); }

  private:
    friend class InferenceSession;
    std::shared_ptr<const Resources> resources_;
    TermMemory memory_;
    const core::ModelPackageConfig& config_;
    core::EngineConfig engine_config_;
    const core::Tokenizer& tokenizer_;
    Floats scales_;
    std::vector<int8_t> weights_;
    std::vector<Ids> candidates_;
    Floats project(int py, const float* x) const;
    std::unique_ptr<PinyinSegmentScorer> segmenter_;
    std::vector<std::string> diagnostics_;
    std::unique_ptr<executorch::extension::Module> pre_module_;
    std::unique_ptr<executorch::extension::Module> post_module_;
};

// A session takes an explicit context per call. Serialize calls on an engine.
class InferenceSession {
  public:
    // Uses a default core_config derived from the model (see
    // core::default_core_config).
    explicit InferenceSession(InferenceEngine& engine);

    // Uses an already-validated core_config (see core::parse_core_config).
    InferenceSession(InferenceEngine& engine, const core::CoreConfig& core_config);

    // Zeroes the context's KV cache and clears its committed ids/cursors.
    InferenceError reset(context::Context& context);

    // Appends newly committed context-vocabulary ids using the strictly
    // causal pass. A leading BOS is accepted and ignored. History is windowed
    // to core_config.max_history_length, evicting the oldest ids down to
    // max_history_length - slack_interval (BOS retained as the attention
    // sink) when the cap would be exceeded.
    InferenceError fill(context::Context& context, const std::vector<int32_t>& new_ids);

    // Replaces the full context snapshot. Reusable causal prefixes are retained.
    InferenceError replace_context(context::Context& context, const std::vector<int32_t>& context_ids);

    void set_dynamic_dictionary(std::shared_ptr<DynamicMemory> memory) {
        if (memory && !memory->compatible(*engine_.resources_))
            throw std::invalid_argument("incompatible dynamic dictionary");
        user_memory_ = std::move(memory);
    }

    // Runs autoregressive beam search over pinyin-vocabulary ids. context_ids
    // may be supplied as the full current context; an empty vector uses the
    // context already committed in `context`. Snapshots reuse the active sliding
    // window. The pinyin window is capped at max_pinyin_length. On
    // cancellation the generation cursors are rolled back so the context is
    // left at its committed history state.
    // Successful results contain up to beam_size() finite-score candidates.
    GenerateResult generate(context::Context& context, const std::vector<int32_t>& pinyin_ids,
                            const std::vector<int32_t>& context_ids = {},
                            CancellationFn cancellation = nullptr,
                            void* cancellation_user_data = nullptr);

    int32_t beam_size() const { return beam_size_; }
    const core::CoreConfig& core_config() const { return core_config_; }

  private:
    std::shared_ptr<DynamicMemory> user_memory_;
    InferenceError prefill(context::Context& context, Ids ids, bool append);
    InferenceEngine& engine_;
    core::CoreConfig core_config_;
    int32_t beam_size_;
};
} // namespace phono::engine
