#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/pinyin_normalizer.hpp"

namespace phono::core {

// Errors reported while parsing / validating a runtime core_config against
// the limits of a loaded model package.
enum class CoreConfigError {
    Ok = 0,
    InvalidJson,
    UnsupportedSchemaVersion,
    BeamSizeMismatch,         // invalid search width
    MaxContextLengthExceeded, // max_context_length + 1 does not fit pre max_seqlen
    MaxPinyinLengthInvalid,   // max_pinyin_length out of range / exceeds post model limit
    MaxHistoryLengthInvalid,  // max_history_length out of range / violates the window invariant
    SlackInvalid,             // slack_interval out of range
    MinAcceptContextInvalid,  // min_accept_context out of range
    DecayInvalid,             // trial_ratio / decay_alpha / decay_lambda out of range
};

const char* core_config_error_name(CoreConfigError error);

enum class SegmentMode { Strict, Safe };

enum class EngineConfigError {
    Ok = 0,
    InvalidJson,
    UnsupportedSchemaVersion,
    InvalidTokenizerConfig,
    InvalidSegmentMode,
    MaxPinyinCharsInvalid,
};

const char* engine_config_error_name(EngineConfigError error);

struct TokenizerEngineConfig {
    PinyinNormalizationConfig normalization;
    bool use_segmenter = true;
    SegmentMode segment_mode = SegmentMode::Safe;
    bool repair = false;
    int32_t max_pinyin_chars = 128;
};

struct EngineConfig {
    std::vector<std::string> dictionaries;
    TokenizerEngineConfig tokenizer;
};

EngineConfigError parse_engine_config(const nlohmann::json& json, EngineConfig& out);

class ModelPackageConfig; // fwd decl, defined below

// Rotary basis shared by native attention inputs.
struct CommonConfig {
    double rope_theta = 1000.0;
};

// Derived from runtime and cache descriptors.
struct PreModelDims {
    int32_t max_seqlen = 128;
    int32_t decoder_layers = 0;
    std::vector<int32_t> self_kv_layers;
    std::vector<int32_t> cross_kv_layers;

    int32_t self_kv_slots() const { return static_cast<int32_t>(self_kv_layers.size()); }
    int32_t cross_kv_slots() const { return static_cast<int32_t>(cross_kv_layers.size()); }
    int32_t mhsa_heads = 1;
    int32_t attn_dim = 0;

    int32_t self_head_dim() const { return attn_dim / mhsa_heads; }
};

// Post graph input limit.
struct PostModelDims {
    int32_t max_seqlen = 32;
};

// Mirrors manifest.json's `vocabs` object.
struct VocabPaths {
    std::string chinese_vocab = "vocabs/chinese_vocab.txt";
    std::string context_vocab = "vocabs/context_vocab.txt";
    std::string pinyin_vocab = "vocabs/pinyin_vocab.txt";
    std::vector<std::string> context_special_tokens = {"bos_token"};
};

// The context-manager/session runtime config. Engine-wide tokenizer and
// segmentation policy lives in EngineConfig instead. It is user supplied at runtime (e.g. passed to
// the C API as a JSON string) and must be validated against the loaded
// model's hard limits before use.
//
// Window guarantees (see parse_core_config):
//   * max_pinyin_length <= post_model.max_seqlen (hard input limit of post)
//   * max_history_length < max_context_length - max_pinyin_length
//     ensures that a full history window plus a full pinyin window still fit
//     inside max_context_length (i.e. before the committed text hits the
//     pre-model cache limit on the next screen-up).
struct CoreConfig {
    int32_t beam_size = 3;
    int32_t slack_interval = 8;       // windowing slack used when evicting history
    int32_t min_accept_context = 8;   // minimum reusable suffix length for slot reuse
    int32_t max_context_length = 127; // committed context-id capacity per slot
    int32_t max_history_length = 56;  // soft cap on committed history ids (pre model)
    int32_t max_pinyin_length = 32;   // cap on the pinyin window fed to post model
    double trial_ratio = 0.25;
    double decay_alpha = 0.5;
    double decay_lambda = 1.0 / 60.0;
};

// Builds a CoreConfig that is guaranteed valid for the given model (used by
// the convenience InferenceSession constructor).
CoreConfig default_core_config(const ModelPackageConfig& model);

// Parses a core_config JSON object (or string) and validates every field
// against the loaded model's limits. On success fills `out` and returns Ok;
// otherwise returns the first failing CoreConfigError and leaves `out`
// untouched. `json` may be either a JSON object value or a string containing
// a JSON object.
CoreConfigError parse_core_config(const nlohmann::json& json, const ModelPackageConfig& model,
                                  CoreConfig& out);

// Runtime / packaging knobs.
struct RuntimeParams {
    std::string pre_model_path = "bins/pre_model.pte";
    std::string post_model_path = "bins/post_model.pte";
};

// Optional gap-scoring model bundled with a 3.0 package. Its absence is a
// supported state: the engine remains usable and auto-segmentation routes to
// checked FMM with a diagnostic warning.
struct SegmenterConfig {
    std::string model_path = "bins/pinyin_segment.pte";
    std::string method = "forward";
    std::string char_vocab = "vocabs/pinyin_char_vocab.txt";
    int32_t min_input_chars = 3;
    int32_t max_input_chars = 512;
    std::string layout = "BHWC";
    std::string quantization = "none";
};

// Top level configuration struct.
nlohmann::json verify_package(const std::string& root, bool model);
class ModelPackageConfig {
  public:
    // Loads and validates `<package_root>/manifest.json`.
    static ModelPackageConfig load(const std::string& package_root);

    // Resolves a path from manifest.json (e.g. "bins/pre_model.pte") against
    // package_root. Absolute input paths are returned unchanged.
    std::string resolve(const std::string& relative_path) const;

    std::string encoding_id;
    std::vector<bool> initials;
    struct Plan {
        int model_dim = 0;
        int post_dim = 0;
        int self_head = 0;
        int post_head = 0;
        int cross_head = 0;
        float post_theta = 0;
        int term_head = 0;
        int self_width = 0;
        int cross_width = 0;
        int term_width = 0;
        int depth = 0;
        int lanes = 0;
        int max_length = 0;
        int max_tokens = 0;
        int max_hits = 0;
        int abbreviation_limit = 0;
        int text = 0;
        int pinyin = 0;
        int chinese = 0;

        int bytes = 0, bits = 0;
        std::vector<int> joint, extra;
        nlohmann::json codec;
    } plan;
    CommonConfig common;
    PreModelDims pre_model;
    PostModelDims post_model;
    VocabPaths vocabs;
    RuntimeParams runtime;
    std::optional<SegmenterConfig> segmenter;

    std::string model_version = "";
    std::string model_format_version;

    std::string package_root;
};

} // namespace phono::core
