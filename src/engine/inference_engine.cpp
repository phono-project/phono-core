#include "engine/inference_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <stdexcept>

#include <executorch/extension/tensor/tensor.h>

#include "algo/pinyin_segment.hpp"

namespace phono::engine {

using executorch::aten::ScalarType;
using executorch::extension::make_tensor_ptr;
using executorch::extension::Module;
using executorch::runtime::EValue;

const char* inference_error_name(InferenceError error) {
    switch (error) {
    case InferenceError::Ok:
        return "ok";
    case InferenceError::InvalidArgument:
        return "invalid_argument";
    case InferenceError::ContextLimitExceeded:
        return "context_limit_exceeded";
    case InferenceError::PinyinLimitExceeded:
        return "pinyin_limit_exceeded";
    case InferenceError::InvalidPinyin:
        return "invalid_pinyin";
    case InferenceError::NoCandidates:
        return "no_candidates";
    case InferenceError::Cancelled:
        return "cancelled";
    case InferenceError::ModelError:
        return "model_error";
    }
    return "unknown";
}

InferenceEngine::InferenceEngine(const std::string& package_root, core::EngineConfig engine_config)
    : resources_(std::make_shared<Resources>(package_root)),
      memory_(*resources_, engine_config.dictionaries), config_(resources_->cfg),
      engine_config_(std::move(engine_config)), tokenizer_(resources_->tok),
      scales_(read_array<float>(config_, "bins/lm_head/scales.f32le", config_.plan.chinese)),
      weights_(read_array<int8_t>(config_, "bins/lm_head/weight.i8",
                                  config_.plan.chinese * config_.plan.model_dim)),
      pre_module_(std::make_unique<Module>(config_.resolve(config_.runtime.pre_model_path))),
      post_module_(std::make_unique<Module>(config_.resolve(config_.runtime.post_model_path))) {
    SingleThread guard;
    if (memory_.skipped())
        diagnostics_.push_back(
            "Incompatible dictionary encoding skipped. Re-encode to enable model retrieval.");
    auto& p = config_.plan;
    int stride = (p.chinese + 7LL) / 8;
    candidates_.resize(p.pinyin);
    auto mask = read_array<uint8_t>(config_, "bins/lm_head/candidates.u8", p.pinyin * stride);
    for (float v : scales_)
        if (v <= 0)
            throw std::runtime_error("invalid LM scale");
    for (int i = 0; i < p.pinyin; i++)
        for (int j = 0; j < config_.plan.chinese; j++)
            if (mask[stride * i + j / 8] & (1 << (j % 8)))
                candidates_[i].push_back(j);
    int n = config_.pre_model.max_seqlen, y = config_.post_model.max_seqlen, b = p.lanes,
        w = p.model_dim;
    int l = config_.pre_model.self_kv_slots(), c = config_.pre_model.cross_kv_slots(),
        d = 2 * p.self_width, k = 2 * p.cross_width, v = 2 * p.term_width;
    load_float_method(*pre_module_, "fill", {{n, w}, {n, p.self_head}, {l, n, d}, {n, n}},
                      std::vector<Ids>(l, {n, d}));
    std::vector<Ids> outputs(l, {b, d});
    outputs.push_back({b, w});
    load_float_method(*pre_module_, "step",
                      {{b, w},
                       {1, p.self_head},
                       {l, b, n, d},
                       {c, y, k},
                       {p.max_tokens, v},
                       {1, p.cross_head},
                       {1, p.term_head}},
                      outputs);
    load_float_method(*post_module_, "forward", {{y, p.post_dim}, {y, p.post_head}},
                      std::vector<Ids>(c, {y, k}));
    if (engine_config_.tokenizer.use_segmenter && config_.segmenter) {
        if (engine_config_.tokenizer.max_pinyin_chars > config_.segmenter->max_input_chars) {
            throw std::invalid_argument(
                "InferenceEngine: tokenizer.max_pinyin_chars exceeds segmenter hard limit");
        }
        segmenter_ = std::make_unique<PinyinSegmentScorer>(config_, *config_.segmenter);
    } else if (engine_config_.tokenizer.use_segmenter) {
        diagnostics_.push_back("pinyin segmenter is unavailable; auto segmentation uses checked FMM");
    }
}

InferenceEngine::~InferenceEngine() = default;

PinyinSegmentationResult InferenceEngine::segment_pinyin(const std::string& input) const {
    SingleThread guard;
    PinyinSegmentationResult result;
    result.input = input;
    const core::NormalizedPinyin normalized =
        core::normalize_pinyin(input, engine_config_.tokenizer.normalization);
    result.canonical_input = normalized.canonical_input;
    result.normalization_events = normalized.events;

    if (normalized.canonical_input.empty()) {
        result.error = InferenceError::InvalidPinyin;
        return result;
    }
    if (normalized.canonical_input.size() >
        static_cast<size_t>(engine_config_.tokenizer.max_pinyin_chars)) {
        result.error = InferenceError::PinyinLimitExceeded;
        return result;
    }

    const bool can_score =
        segmenter_ != nullptr &&
        normalized.canonical_input.size() >= static_cast<size_t>(segmenter_->min_input_chars());
    result.strategy = can_score ? "scorer_viterbi" : "checked_fmm";

    // Strict validation happens before executing the scorer, avoiding model
    // work for inputs that have no fully legal route.
    algo::SegmentationPath strict_path;
    if (engine_config_.tokenizer.segment_mode == core::SegmentMode::Strict) {
        strict_path = algo::decode_gap_viterbi(
            normalized.canonical_input, tokenizer_.pinyin_trie(), normalized.forced_boundaries,
            std::vector<float>(normalized.forced_boundaries.size(), 0.0f), false);
        if (!strict_path.reachable) {
            result.error = InferenceError::InvalidPinyin;
        }
    }

    algo::SegmentationPath path;
    try {
        if (result.error == InferenceError::InvalidPinyin) {
            // Build a diagnostic-only path so strict callers can still point
            // at the original invalid bytes.
            path = algo::decode_gap_viterbi(
                normalized.canonical_input, tokenizer_.pinyin_trie(), normalized.forced_boundaries,
                std::vector<float>(normalized.forced_boundaries.size(), 0.0f), true);
        } else if (can_score) {
            path = algo::decode_gap_viterbi(
                normalized.canonical_input, tokenizer_.pinyin_trie(), normalized.forced_boundaries,
                segmenter_->score(normalized.canonical_input),
                engine_config_.tokenizer.segment_mode == core::SegmentMode::Safe);
        } else if (engine_config_.tokenizer.segment_mode == core::SegmentMode::Strict) {
            path = std::move(strict_path);
        } else {
            path = algo::separate_fmm_checked(normalized.canonical_input, tokenizer_.pinyin_trie(),
                                              normalized.forced_boundaries);
        }
    } catch (...) {
        result.error = InferenceError::ModelError;
        return result;
    }

    auto append_invalid = [&](const algo::PinyinEdge& edge, const std::string& replacement) {
        const size_t source_begin = normalized.source_offsets[edge.begin];
        const size_t source_end = normalized.source_offsets[edge.end - 1] + 1;
        const std::string original = input.substr(source_begin, source_end - source_begin);
        if (!result.invalid_ranges.empty() && result.invalid_ranges.back().end == source_begin) {
            auto& previous = result.invalid_ranges.back();
            previous.end = source_end;
            previous.text += original;
            previous.replacement += replacement;
        } else {
            result.invalid_ranges.push_back(
                InvalidPinyinRange{source_begin, source_end, original, replacement});
        }
    };

    for (const auto& edge : path.edges) {
        const std::string token = normalized.canonical_input.substr(edge.begin, edge.end - edge.begin);
        if (!edge.invalid) {
            result.segments.push_back(token);
            result.normalized_input += token;
            continue;
        }

        std::string replacement;
        if (engine_config_.tokenizer.segment_mode == core::SegmentMode::Safe &&
            engine_config_.tokenizer.repair) {
            replacement = tokenizer_.pinyin_token(tokenizer_.find_pinyin_id_nearest(token));
            if (!replacement.empty()) {
                result.segments.push_back(replacement);
                result.normalized_input += replacement;
            }
        }
        append_invalid(edge, replacement);
        const size_t source_begin = normalized.source_offsets[edge.begin];
        const size_t source_end = normalized.source_offsets[edge.end - 1] + 1;
        if (engine_config_.tokenizer.segment_mode == core::SegmentMode::Safe) {
            result.normalization_events.push_back(core::PinyinNormalizationEvent{
                replacement.empty() ? "invalid_deleted" : "invalid_repaired", source_begin, source_end,
                input.substr(source_begin, source_end - source_begin), replacement});
        }
    }

    if (result.error == InferenceError::InvalidPinyin) {
        result.segments.clear();
        result.normalized_input.clear();
        return result;
    }
    if (!path.reachable || result.normalized_input.empty()) {
        result.error = InferenceError::InvalidPinyin;
        result.segments.clear();
        result.normalized_input.clear();
        return result;
    }
    result.error = InferenceError::Ok;
    return result;
}

namespace {
// Tensor storage belongs to the caller and stays alive through execute().
struct Call {
    std::vector<executorch::extension::TensorPtr> refs;
    std::vector<EValue> args;
    void add(Floats& data, Ids shape) {
        refs.push_back(make_tensor_ptr(shape, data.data(), ScalarType::Float));
        args.emplace_back(*refs.back());
    }
    std::vector<Floats> run(Module& module, const char* method, Ids sizes) {
        auto output = module.execute(method, args);
        if (!output.ok() || output->size() != sizes.size())
            throw std::runtime_error(method);
        std::vector<Floats> result;
        for (size_t i = 0; i < sizes.size(); i++) {
            if (!output->at(i).isTensor())
                throw std::runtime_error(method);
            auto t = output->at(i).toTensor();
            if (t.scalar_type() != ScalarType::Float || t.numel() != sizes[i])
                throw std::runtime_error(method);
            auto p = t.const_data_ptr<float>();
            result.emplace_back(p, p + sizes[i]);
        }
        return result;
    }
};
Floats gather(const Floats& table, const Ids& ids, int width) {
    Floats x(ids.size() * width);
    for (size_t i = 0; i < ids.size(); i++) {
        if (ids[i] < 0 || size_t(ids[i]) >= table.size() / width)
            throw std::invalid_argument("embedding id");
        std::copy_n(table.data() + ids[i] * width, width, x.data() + i * width);
    }
    return x;
}
// Only committed, unconditional KV is persistent. The last token is evaluated
// again by step with cross attention, never written back to this cache.
float* cache(context::Context& c, int layer, int side) {
    return c.self_kv.data() + (2 * layer + side) * c.self_kv.batch_stride_elements();
}
// Materialize position-dependent attention inputs only for this invocation.
// An optional gap after BOS permits transactional window eviction.
Floats history(context::Context& c, const Resources& r, int n, int gap = 0) {
    auto& cfg = r.cfg;
    auto& p = cfg.plan;
    int w = p.self_width, layers = cfg.pre_model.self_kv_slots();
    Floats result(std::max(1, layers * n * 2 * w));

    for (int l = 0; l < layers; ++l)
        for (int i = 0; i < n; ++i) {
            auto dst = result.data() + (l * n + i) * 2 * w;
            for (int side = 0; side < 2; ++side)
                std::copy_n(cache(c, l, side) + (i + (i ? gap : 0)) * w, w, dst + side * w);
            r.self_positions.apply(dst, i, w);
        }
    return result;
}
} // namespace
namespace {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Sign-extend both operands. maddubs saturates its adjacent pair sums.
__attribute__((target("avx2"))) int dot_avx2(const int8_t* a, const int8_t* w, int width) {
    auto sum = _mm256_setzero_si256();
    for (int i = 0; i < width; i += 16) {
        auto x = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        auto y = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, y));
    }
    auto v = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
}
#endif
int64_t dot(const int8_t* a, const int8_t* w, int width) {
    if (width % 16 || width > INT32_MAX / (128 * 128)) {
        int64_t sum = 0;
        for (int i = 0; i < width; ++i)
            sum += int(a[i]) * w[i];
        return sum;
    }
#if defined(__aarch64__)
    int32x4_t sum = vdupq_n_s32(0);
    for (int i = 0; i < width; i += 16) {
        auto x = vld1q_s8(a + i), y = vld1q_s8(w + i);
#if defined(__ARM_FEATURE_DOTPROD)
        sum = vdotq_s32(sum, x, y);
#else
        sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(x), vget_low_s8(y)));
        sum = vpadalq_s16(sum, vmull_high_s8(x, y));
#endif
    }
    return vaddvq_s32(sum);
#else
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2"))
        return dot_avx2(a, w, width);
#endif
    int32_t sum = 0;
    for (int i = 0; i < width; i++)
        sum += int32_t(w[i]) * a[i];
    return sum;
#endif
}
} // namespace
Floats InferenceEngine::project(int py, const float* x) const {
    int width = config_.plan.model_dim;
    float maxabs = 1e-9f;
    for (int i = 0; i < width; i++) {
        if (!std::isfinite(x[i]))
            throw std::runtime_error("invalid activation");
        maxabs = std::max(maxabs, std::abs(x[i]));
    }
    float scale = maxabs / 127;
    std::vector<int8_t> a(width);
    for (int i = 0; i < width; i++)
        a[i] = static_cast<int8_t>(std::nearbyint(x[i] / scale));
    Floats logits;
    logits.reserve(candidates_[py].size());
    for (auto id : candidates_[py]) {
        auto sum = dot(a.data(), weights_.data() + id * width, width);
        logits.push_back(sum * scale * scales_[id]);
    }
    return logits;
}
InferenceSession::InferenceSession(InferenceEngine& e)
    : InferenceSession(e, core::default_core_config(e.config())) {}
InferenceSession::InferenceSession(InferenceEngine& e, const core::CoreConfig& cfg)
    : engine_(e), core_config_(cfg), beam_size_(cfg.beam_size) {
    if (cfg.beam_size < 1 || cfg.beam_size > 256 ||
        cfg.max_pinyin_length > e.config().post_model.max_seqlen ||
        cfg.max_history_length + cfg.max_pinyin_length >= e.config().pre_model.max_seqlen)
        throw std::invalid_argument("runtime limits");
}
InferenceError InferenceSession::reset(context::Context& c) {
    c.clear();
    return InferenceError::Ok;
}
InferenceError InferenceSession::fill(context::Context& c, const Ids& added) {
    Ids ids(c.context_ids(), c.context_ids() + c.context_ids_len());
    ids.insert(ids.end(),
               added.begin() + (!added.empty() && added.front() == engine_.config().plan.text - 1),
               added.end());
    return prefill(c, std::move(ids), true);
}
InferenceError InferenceSession::replace_context(context::Context& c, const Ids& input) {
    const int bos = engine_.config().plan.text - 1;
    return prefill(c, Ids(input.begin() + (!input.empty() && input.front() == bos), input.end()), false);
}
InferenceError InferenceSession::prefill(context::Context& c, Ids ids, bool append) {
    SingleThread guard;
    auto& cfg = engine_.config();
    auto& p = cfg.plan;
    int bos = p.text - 1;
    if (std::any_of(ids.begin(), ids.end(), [&](int i) { return i < 0 || i >= bos; }))
        return InferenceError::InvalidArgument;
    if (ids.empty())
        return reset(c);
    int old = c.has_history() ? c.context_ids_len() : 0;
    int gap = 0;
    // Explicit appends have a known boundary, even for repeated tokens.
    const int window = append ? 0 : c.snapshot_window(ids, core_config_);
    if (window) {
        ids.erase(ids.begin(), ids.end() - window);
    } else if (ids.size() > size_t(core_config_.max_history_length)) {
        auto target = core_config_.max_history_length - core_config_.slack_interval;
        auto drop = ids.size() - target;
        ids.erase(ids.begin(), ids.end() - target);
        if (append) {
            gap = std::min(drop, size_t(old));
        } else {
            // Direct replacement can also cross the cap in one multi-token
            // commit, without get_context_auto having shifted the slot.
            for (int offset = std::max(0, old - target);
                 offset <= old - core_config_.min_accept_context; ++offset) {
                if (std::equal(c.context_ids() + offset, c.context_ids() + old, ids.begin())) {
                    gap = offset;
                    break;
                }
            }
        }
    }
    if (ids.size() > size_t(c.context_ids_capacity()))
        return InferenceError::ContextLimitExceeded;
    int kept = 0;
    while (kept < old - gap && kept < int(ids.size()) && ids[kept] == c.context_ids()[gap + kept])
        ++kept;
    if (!gap && kept == int(ids.size())) {
        c.truncate_context_ids(kept);
        return InferenceError::Ok;
    }
    try {
        Ids suffix(ids.begin() + kept, ids.end());
        int h = kept ? kept + 1 : 0;
        if (!h)
            suffix.insert(suffix.begin(), bos);
        int n = suffix.size(), d = 2 * p.self_width, layers = cfg.pre_model.self_kv_slots();
        auto x = gather(engine_.resources_->text, suffix, p.model_dim);
        auto pos = engine_.resources_->self_positions.slice(h, n);
        auto past = history(c, *engine_.resources_, h, gap);
        Floats mask(n * n);
        for (int i = 0; i < n; ++i)
            std::fill(mask.begin() + i * n + i + 1, mask.begin() + (i + 1) * n,
                      -std::numeric_limits<float>::infinity());
        Call call;
        call.add(x, {n, p.model_dim});
        call.add(pos, {n, p.self_head});
        call.add(past, {layers, h, d});
        call.add(mask, {n, n});
        auto out = call.run(*engine_.pre_module_, "fill", Ids(layers, n * d));
        if (gap)
            c.shift_cached_tokens(gap, kept);
        for (int l = 0; l < layers; ++l)
            for (int side = 0; side < 2; side++)
                for (int i = 0; i < n; i++)
                    std::copy_n(out[l].data() + i * d + side * p.self_width, p.self_width,
                                cache(c, l, side) + (h + i) * p.self_width);
        c.truncate_context_ids(0);
        c.append_context_ids(ids.data(), ids.size());
        c.set_current_seqlen(h + n);
        c.set_history_seqlen(h + n);

        return InferenceError::Ok;
    } catch (const std::exception&) {
        return InferenceError::ModelError;
    }
}
GenerateResult InferenceSession::generate(context::Context& c, const Ids& y, const Ids& context,
                                          CancellationFn cancel, void* user) {
    SingleThread guard;
    auto fail = [&](InferenceError error) {
        return GenerateResult{error, {}, c.history_seqlen(), c.history_seqlen()};
    };
    if (y.size() > size_t(core_config_.max_pinyin_length))
        return fail(InferenceError::PinyinLimitExceeded);
    auto& cfg = engine_.config();
    auto& plan = cfg.plan;
    for (auto py : y)
        if (py < 0 || py >= plan.pinyin)
            return fail(InferenceError::InvalidArgument);
    if (cancel && cancel(user))
        return fail(InferenceError::Cancelled);
    if (!context.empty() || (!c.has_history() && !c.empty())) {
        auto status = context.empty() ? fill(c, {}) : replace_context(c, context);
        if (status != InferenceError::Ok)
            return fail(status);
    }
    if (c.context_ids_len() >= core_config_.max_history_length) {
        int keep = core_config_.max_history_length - core_config_.slack_interval,
            drop = c.context_ids_len() - keep;
        if (drop)
            c.retain(drop, keep);
    }
    if (y.empty())
        return {InferenceError::Ok, {BeamResult{}}, c.history_seqlen(), c.history_seqlen()};
    try {
        int n = c.context_ids_len(), p = y.size();
        Ids ctx(c.context_ids(), c.context_ids() + n);
        auto mem = engine_.memory_.recall(ctx, y);
        int w = plan.model_dim, d = 2 * plan.self_width, v = 2 * plan.term_width,
            k = 2 * plan.cross_width;
        int l = cfg.pre_model.self_kv_slots(), slots = cfg.pre_model.cross_kv_slots(),
            lanes = plan.lanes;
        const auto& r = *engine_.resources_;
        auto py = gather(engine_.resources_->pinyin, y, plan.post_dim),
             positions = r.post_positions.slice(1, p);
        Call post;
        post.add(py, {p, plan.post_dim});
        post.add(positions, {p, plan.post_head});
        Floats keys;
        for (auto& part : post.run(*engine_.post_module_, "forward", Ids(slots, p * k))) {
            for (int i = 0; i < p; i++)
                r.cross_positions.apply(part.data() + i * k, i + 1, plan.cross_width);
            keys.insert(keys.end(), part.begin(), part.end());
        }
        auto prefix = history(c, *engine_.resources_, n);
        std::vector<BeamResult> beams(1);
        // Only speculative suffixes diverge. Share the immutable prefix across all lanes.
        std::vector<Floats> paths(1);
        for (int step = 0; step < p; ++step) {
            int h = n + step, syllable = y[step];
            auto pos = r.self_positions.slice(h, 1), rp = r.cross_positions.slice(step, 1),
                 rt = r.term_positions.slice(step, 1);
            std::vector<std::tuple<float, int, int>> pool;
            Floats hist(std::max(1, l * lanes * h * d));
            for (int base = 0; base < int(beams.size()); base += lanes) {
                if (cancel && cancel(user))
                    return fail(InferenceError::Cancelled);
                int count = std::min(lanes, int(beams.size()) - base);
                Ids ids(lanes, n ? ctx.back() : plan.text - 1);
                for (int a = 0; a < lanes; ++a) {
                    int b = base + a % count;
                    if (step)
                        ids[a] = engine_.tokenizer_.chinese_id_to_context_id(beams[b].pred_ids.back());
                    for (int j = 0; j < l; ++j) {
                        auto dst = hist.data() + (j * lanes + a) * h * d;
                        std::copy_n(prefix.data() + j * n * d, n * d, dst);
                        for (int i = 0; i < step; ++i)
                            std::copy_n(paths[b].data() + (i * l + j) * d, d, dst + (n + i) * d);
                    }
                }
                auto x = gather(engine_.resources_->text, ids, w);
                Call call;
                call.add(x, {lanes, w});
                call.add(pos, {1, plan.self_head});
                call.add(hist, {l, lanes, h, d});
                call.add(keys, {slots, p, k});
                call.add(mem, {int(mem.size() / v), v});
                call.add(rp, {1, plan.cross_head});
                call.add(rt, {1, plan.term_head});
                Ids sizes(l, lanes * d);
                sizes.push_back(lanes * w);
                auto out = call.run(*engine_.pre_module_, "step", sizes);
                for (int a = 0; a < count; ++a) {
                    int b = base + a;
                    if (step + 1 < p)
                        for (int j = 0; j < l; ++j) {
                            auto src = out[j].data() + a * d;
                            r.self_positions.apply(src, h, plan.self_width);
                            paths[b].insert(paths[b].end(), src, src + d);
                        }
                    auto logits = engine_.project(syllable, out.back().data() + a * w);
                    if (logits.empty())
                        return fail(InferenceError::NoCandidates);
                    float m = *std::max_element(logits.begin(), logits.end()), s = 0;
                    for (auto v : logits)
                        s += std::exp(v - m);
                    m += std::log(s);
                    if (!std::isfinite(m))
                        return fail(InferenceError::ModelError);
                    for (size_t j = 0; j < logits.size(); j++)
                        pool.emplace_back(float(beams[b].score) + logits[j] - m, b,
                                          engine_.candidates_[syllable][j]);
                }
            }
            int active = std::min<size_t>(beam_size_, pool.size());
            std::vector<Floats> next_paths;
            std::partial_sort(pool.begin(), pool.begin() + active, pool.end(), std::greater<>());
            std::vector<BeamResult> next;
            for (int b = 0; b < active; b++) {
                auto [score, parent, id] = pool[b];
                next.push_back(beams[parent]);
                if (step + 1 < p)
                    next_paths.push_back(paths[parent]);
                next.back().score = score;
                next.back().pred_ids.push_back(id);
            }
            beams = std::move(next);
            paths.swap(next_paths);
        }
        if (cancel && cancel(user))
            return fail(InferenceError::Cancelled);
        for (auto& beam : beams)
            beam.decoded = engine_.tokenizer_.ids_to_text(beam.pred_ids);
        return {InferenceError::Ok, std::move(beams), n + p, c.history_seqlen()};
    } catch (const std::exception&) {
        return fail(InferenceError::ModelError);
    }
}
} // namespace phono::engine
