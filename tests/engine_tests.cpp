// Model-based session tests. These exercise the real InferenceSession against
// a v3 model package. They require the PHONO_TEST_MODEL_DIR environment
// variable. Release verification also sets PHONO_REQUIRE_TEST_MODEL, making
// a missing model a failure instead of a skip.
//
// Covered here:
//   * stateless session driving a context slot through fill + generate
//   * cancellation via a callback + generation-cursor rollback
//   * max_pinyin_length enforcement
//   * max_history_length windowing (eviction keeps BOS as the attention sink)

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <thread>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "context/context.hpp"
#include "core/config.hpp"
#include "core/tokenizer.hpp"
#include "engine/inference_engine.hpp"

namespace {

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct CancellationTrigger {
    int max_steps = 0; // allow this many generation steps, then cancel
    int steps = 0;
};

bool cancel_after_n_steps(void* user_data) {
    auto* trigger = static_cast<CancellationTrigger*>(user_data);
    return trigger->steps++ >= trigger->max_steps;
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? value : nullptr;
}

std::vector<int32_t> pinyin_ids(const phono::core::Tokenizer& tokenizer,
                                std::initializer_list<const char*> tokens) {
    std::vector<int32_t> output;
    for (const char* token : tokens) {
        const auto id = tokenizer.find_pinyin_id_exact(token);
        if (!id)
            throw std::runtime_error(std::string("missing pinyin token: ") + token);
        output.push_back(*id);
    }
    return output;
}

void test_explicit_syllables_without_segmenter(const std::string& package_root) {
    const auto original = phono::core::ModelPackageConfig::load(package_root);
    {
        phono::core::EngineConfig explicit_syllables;
        explicit_syllables.tokenizer.use_segmenter = false;
        explicit_syllables.tokenizer.max_pinyin_chars = original.segmenter->max_input_chars + 1;
        phono::engine::InferenceEngine engine(package_root, explicit_syllables);
        check(!engine.smart_segmenter_available(),
              "disabled segmentation must not load the scorer assets");
        check(engine.diagnostics().empty(),
              "intentionally disabled segmenter must not report missing-scorer fallback");
        const auto core = phono::core::default_core_config(engine.config());
        phono::context::ContextManager manager(engine.config(), 1, core);
        phono::engine::InferenceSession session(engine, core);
        const auto ids = pinyin_ids(engine.tokenizer(), {"ni", "hao"});
        const auto result = session.generate(manager.get_context_by_id(0), ids);
        check(result.ok() && !result.beams.empty() && result.beams.front().decoded == "你好",
              "exact syllable generation must work without segmenter assets");
    }
}

void run(const std::string& package_root) {
    phono::engine::InferenceEngine engine(package_root);
    const auto& cfg = engine.config();
    const auto& tokenizer = engine.tokenizer();

    check(engine.smart_segmenter_available(), "3.0 test package should load its gap scorer");
    const auto segmented = engine.segment_pinyin("nihaoma");
    check(segmented.ok() && segmented.segments == std::vector<std::string>({"ni", "hao", "ma"}),
          "smart segmenter should decode nihaoma as ni hao ma");
    const auto short_input = engine.segment_pinyin("pb");
    check(short_input.ok() && short_input.strategy == "checked_fmm" &&
              short_input.segments == std::vector<std::string>({"p", "b"}),
          "two-character input should bypass the scorer and use checked FMM");
    const auto normalized = engine.segment_pinyin("jvan");
    check(normalized.ok() && normalized.normalized_input == "juan" &&
              normalized.segments == std::vector<std::string>({"juan"}),
          "j/q/x/y + v normalization should produce a legal token");
    const auto invalid = engine.segment_pinyin("pv");
    check(invalid.ok() && invalid.normalized_input == "p" && invalid.invalid_ranges.size() == 1 &&
              invalid.invalid_ranges.front().begin == 1 && invalid.invalid_ranges.front().end == 2,
          "safe mode should delete and locate unavoidable invalid characters");
    check(engine.segment_pinyin("iiiiii").error == phono::engine::InferenceError::InvalidPinyin,
          "safe mode should reject a result that becomes empty");

    // Check the model-derived default and the shipped demo configuration together.
    const auto defaults = phono::core::default_core_config(cfg);
    if (defaults.max_context_length - defaults.max_pinyin_length > 56) {
        std::ifstream file("core_configs/context_manager.json");
        const auto settings = nlohmann::json::parse(file);
        check(settings.at("max_history_length") == defaults.max_history_length &&
                  settings.at("slack_interval") == defaults.slack_interval,
              "demo and engine history defaults must agree");
        phono::context::ContextManager slots(cfg, 1, defaults);
        auto& history = slots.get_context_by_id(0);
        phono::engine::InferenceSession automatic(engine);
        const auto phrase = tokenizer.encode_context("你好世界你好");
        check(!phrase.empty(), "expected encodable history");
        std::vector<int32_t> ids;
        for (int i = 0; i < 56; ++i) ids.push_back(phrase[i % phrase.size()]);
        check(automatic.fill(history, ids) == phono::engine::InferenceError::Ok &&
                  history.context_ids_len() == 56, "keep the full window until generation");
        const auto bos = history.self_kv.snapshot_batch_slice(0, 0, 1);
        const auto tail = history.self_kv.snapshot_batch_slice(0, 9, 48);
        check(automatic.generate(history, pinyin_ids(tokenizer, {"ni"})).ok() &&
                  history.context_ids_len() == 48 && history.history_seqlen() == 49 &&
                  std::equal(ids.begin() + 8, ids.end(), history.context_ids()) &&
                  history.self_kv.snapshot_batch_slice(0, 0, 1) == bos &&
                  history.self_kv.snapshot_batch_slice(0, 1, 48) == tail,
              "generation at the default cap must retain BOS and the newest 48 raw KV rows");
    }

    if (defaults.max_history_length == 56) {
        // Mirror an IME: replay the same full snapshot on every keystroke,
        // then move a fixed-size surrounding-text window by one on commit.
        phono::context::ContextManager slots(cfg, 3, defaults);
        phono::engine::InferenceSession automatic(engine);
        const auto ni = pinyin_ids(tokenizer, {"ni"});
        std::vector<int32_t> snapshot(192);
        for (int i = 0; i < 192; ++i) snapshot[i] = i + 1;
        auto* slot = slots.get_context_auto(snapshot);
        check(automatic.replace_context(*slot, snapshot) == phono::engine::InferenceError::Ok &&
                  slot->context_ids_len() == 48, "cold long snapshot retains the newest window");
        // Tag the BOS row to detect full refills even on deterministic kernels.
        const float original = slot->self_kv.data()[0];
        slot->self_kv.data()[0] = std::nextafter(original, 1.f + original);
        const auto bos = slot->self_kv.snapshot_batch_slice(0, 0, 1);
        for (int i = 0; i < 25; ++i) {
            const int before = 48 + i % 8;
            const auto rows = slot->self_kv.snapshot_batch_slice(0, 1, before);
            check(slots.get_context_auto(snapshot) == slot && slot->context_ids_len() == before &&
                      automatic.replace_context(*slot, snapshot) == phono::engine::InferenceError::Ok &&
                      slot->self_kv.snapshot_batch_slice(0, 1, before) == rows,
                  "unchanged long history must reuse the active slot and every cached row");
            snapshot.erase(snapshot.begin());
            snapshot.push_back(193 + i);
            check(slots.get_context_auto(snapshot) == slot && slot->context_ids_len() == before &&
                      automatic.replace_context(*slot, snapshot) == phono::engine::InferenceError::Ok &&
                      slot->context_ids_len() == before + 1 &&
                      slot->self_kv.snapshot_batch_slice(0, 1, before) == rows,
                  "append only the new token to a moving snapshot");
            const int after = before == 55 ? 48 : before + 1;
            const auto retained = slot->self_kv.snapshot_batch_slice(0, before + 2 - after, after);
            check(automatic.generate(*slot, ni).ok() && slot->context_ids_len() == after &&
                      slot->history_seqlen() == after + 1 &&
                      std::equal(snapshot.end() - after, snapshot.end(), slot->context_ids()) &&
                      slot->self_kv.snapshot_batch_slice(0, 0, 1) == bos &&
                      slot->self_kv.snapshot_batch_slice(0, 1, after) == retained,
                  "slide without recomputing BOS or retained KV");
        }
        const auto tail = slot->self_kv.snapshot_batch_slice(0, 12, 38);
        for (int i = 0; i < 10; ++i) snapshot.push_back(220 + i);
        check(slots.get_context_auto(snapshot) == slot && slot->context_ids_len() == 38 &&
                  automatic.replace_context(*slot, snapshot) == phono::engine::InferenceError::Ok &&
                  slot->context_ids_len() == 48 &&
                  slot->self_kv.snapshot_batch_slice(0, 1, 38) == tail,
              "multi-token overflow reuses the surviving suffix");
        snapshot.erase(snapshot.begin(), snapshot.end() - 56);
        check(slots.get_context_auto(snapshot) == slot &&
                  automatic.replace_context(*slot, snapshot) == phono::engine::InferenceError::Ok &&
                  slot->context_ids_len() == 48 && slot->self_kv.snapshot_batch_slice(0, 0, 1) == bos,
              "replaying exactly the cap after eviction must not restore discarded tokens");
    }

    // Exercise the real fixture with a shorter pinyin window.
    phono::core::CoreConfig core;

    core.max_context_length = cfg.pre_model.max_seqlen - 1;
    core.max_pinyin_length = std::min<int32_t>(4, cfg.post_model.max_seqlen);
    core.max_history_length = std::max<int32_t>(1, core.max_context_length - core.max_pinyin_length - 1);
    core.slack_interval = std::max<int32_t>(1, core.max_history_length / 4);

    phono::context::ContextManager manager(cfg, 1, core);
    phono::context::Context* slot = &manager.get_context_by_id(0);
    phono::engine::InferenceSession session(engine, core);
    check(session.beam_size() == core.beam_size,
          "a new session should report its configured beam width before first use");

    // --- stateless fill + generate ---
    const std::vector<int32_t> pinyin = pinyin_ids(tokenizer, {"ni", "hao"});
    check(!pinyin.empty(), "ni hao should encode to pinyin ids");
    check(slot->context_ids_len() == 0, "a fresh slot must start empty");
    phono::engine::GenerateResult first = session.generate(*slot, pinyin);
    check(first.ok(), "first generate should succeed");
    check(!first.beams.empty(), "first generate should return beams");
    check(static_cast<int32_t>(first.beams.size()) == session.beam_size(),
          "beam count should match the configured beam width");
    check(first.beams[0].decoded == "你好", "expected 'ni hao' to decode to 你好");

    // Sparse syllables may expose fewer candidates than the fixed pass-2 batch.
    const auto shei = pinyin_ids(tokenizer, {"shei"});
    const auto sparse = session.generate(*slot, shei);
    check(sparse.ok(), "a non-empty sparse candidate set should succeed");
    check(sparse.beams.size() == 1 && sparse.beams[0].decoded == "谁",
          "shei should return its sole finite candidate");

    const auto shei_me = pinyin_ids(tokenizer, {"shei", "me"});
    const auto expanded = session.generate(*slot, shei_me);
    check(expanded.ok(), "a sparse first step should continue recursively");
    check(static_cast<int32_t>(expanded.beams.size()) == session.beam_size(),
          "later steps should be able to refill inactive beam lanes");
    for (const auto& beam : expanded.beams) {
        check(beam.decoded.rfind("谁", 0) == 0,
              "expanded candidates must preserve the sole valid first token");
    }

    // Reset only invalidates the cursors. Dirty KV data from the previous run
    // must be safely overwritten or masked and produce the same result.
    check(session.reset(*slot) == phono::engine::InferenceError::Ok,
          "reset after generation should succeed");
    first = session.generate(*slot, pinyin);
    check(first.ok() && first.beams[0].decoded == "你好",
          "generation after a dirty-cache reset should remain deterministic");

    const std::vector<int32_t> committed = tokenizer.encode_context(first.beams[0].decoded);
    check(session.fill(*slot, committed) == phono::engine::InferenceError::Ok,
          "filling the committed candidate should succeed");
    check(slot->context_ids_len() == static_cast<int32_t>(committed.size()),
          "committed ids should be stored in the context slot");
    check(slot->history_seqlen() == 1 + slot->context_ids_len(),
          "history_seqlen should count BOS + committed ids");

    const auto clean = slot->self_kv.snapshot_batch_slice(0, 0, slot->history_seqlen());
    for (int width : {1, 3, 5, 7}) {
        auto options = core;
        options.beam_size = width;
        phono::engine::InferenceSession other(engine, options);
        auto result = other.generate(*slot, pinyin);
        check(result.ok() && int(result.beams.size()) == width, "runtime beam width");
        for (int i = 1; i < width; ++i)
            check(result.beams[i - 1].score >= result.beams[i].score, "global beam ranking");
        check(slot->self_kv.snapshot_batch_slice(0, 0, slot->history_seqlen()) == clean,
              "shared history independent of beam width");
    }
    auto aligned = session.generate(*slot, pinyin);
    check(aligned.ok() && !aligned.beams.empty(), "contextual decoding");
    for (int cancel_poll : {-1, 1, 3}) {
        CancellationTrigger boundary_trigger{cancel_poll, 0};
        const auto result = session.generate(
            *slot, pinyin, {}, cancel_poll < 0 ? nullptr : cancel_after_n_steps, &boundary_trigger);
        check(cancel_poll < 0 ? result.ok() : result.error == phono::engine::InferenceError::Cancelled,
              "boundary cancellation status mismatch");
        for (int b = 0; b < slot->self_kv.batch_size(); ++b)
            check(slot->self_kv.snapshot_batch_slice(b, 0, slot->history_seqlen()) == clean,
                  "generation must restore all committed causal history");
    }
    // Committing a non-leading candidate after cancellation must agree with a
    // fresh unconditional prefill of the same selected text.
    const auto selected = tokenizer.encode_context(aligned.beams.back().decoded);
    check(session.fill(*slot, selected) == phono::engine::InferenceError::Ok,
          "commit after conditional generation failed");
    phono::context::ContextManager fresh_manager(cfg, 1, core);
    auto& fresh_slot = fresh_manager.get_context_by_id(0);
    std::vector<int32_t> combined = committed;
    combined.insert(combined.end(), selected.begin(), selected.end());
    check(session.fill(fresh_slot, combined) == phono::engine::InferenceError::Ok,
          "fresh reference fill failed");
    check(slot->self_kv.snapshot_batch_slice(0, 0, committed.size() + 1) == clean,
          "append rewrote old cache");
    const auto continued = session.generate(*slot, pinyin);
    const auto fresh = session.generate(fresh_slot, pinyin);
    check(continued.ok() && fresh.ok() && continued.beams.size() == fresh.beams.size(),
          "continuation comparison failed");
    for (size_t b = 0; b < fresh.beams.size(); ++b) {
        check(continued.beams[b].pred_ids == fresh.beams[b].pred_ids,
              "committed candidate changed subsequent predictions");
        check(std::abs(continued.beams[b].score - fresh.beams[b].score) < 1e-3,
              "committed candidate retained conditional cache state");
    }

    // A second window with explicit full context: the committed history is
    // reused and only the new suffix is generated against.
    const std::vector<int32_t> context2 = tokenizer.encode_context("你好世界");
    const std::vector<int32_t> pinyin2 = pinyin_ids(tokenizer, {"shi", "jie"});
    phono::engine::GenerateResult second = session.generate(*slot, pinyin2, context2);
    check(second.ok(), "generate with explicit context should succeed");
    check(second.beams[0].decoded == "世界", "expected 'shi jie' after 你好 to decode to 世界");

    // --- cancellation rolls back the generation cursor ---
    const int32_t committed_history_seqlen = slot->history_seqlen();
    const std::vector<int32_t> long_pinyin = pinyin_ids(tokenizer, {"ni", "hao", "shi", "jie"});
    CancellationTrigger trigger;
    trigger.max_steps = 0; // cancel on the very first poll (before any token)
    phono::engine::GenerateResult cancelled =
        session.generate(*slot, long_pinyin, {}, cancel_after_n_steps, &trigger);
    check(cancelled.error == phono::engine::InferenceError::Cancelled,
          "cancellation should surface as Cancelled");
    check(cancelled.current_seqlen == cancelled.history_seqlen,
          "cancelled generate must roll back current_seqlen to the committed history");
    check(slot->current_seqlen() == slot->history_seqlen(),
          "context cursors must be rolled back in the slot");
    check(slot->history_seqlen() == committed_history_seqlen,
          "history_seqlen must be unchanged by the cancelled generate");

    // Cancelling mid-generation also rolls the cursor back.
    trigger.steps = 0;
    trigger.max_steps = 1; // cancel after the first expansion step
    cancelled = session.generate(*slot, long_pinyin, {}, cancel_after_n_steps, &trigger);
    check(cancelled.error == phono::engine::InferenceError::Cancelled,
          "mid-generation cancellation should surface as Cancelled");
    check(cancelled.current_seqlen == cancelled.history_seqlen,
          "mid-generation cancellation must roll back current_seqlen");
    check(slot->current_seqlen() == slot->history_seqlen(),
          "slot cursors must be rolled back after mid-generation cancellation");
    check(slot->history_seqlen() == committed_history_seqlen,
          "history_seqlen must be unchanged by mid-generation cancellation");

    // A retry after cancellation still works from the committed history.
    phono::engine::GenerateResult retry = session.generate(*slot, pinyin);
    check(retry.ok(), "generate after cancellation should succeed");
    check(!retry.beams.empty(), "retry should return beams");
    check(retry.current_seqlen >= retry.history_seqlen,
          "retry cursors should advance consistently from the committed history");

    // --- max_pinyin_length enforcement ---
    const std::vector<int32_t> too_long(core.max_pinyin_length + 1, pinyin.front());
    phono::engine::GenerateResult limited = session.generate(*slot, too_long);
    check(limited.error == phono::engine::InferenceError::PinyinLimitExceeded,
          "pinyin window beyond max_pinyin_length must be rejected");

    // --- max_history_length windowing ---
    session.reset(*slot);
    const int32_t target = core.max_history_length - core.slack_interval;
    std::vector<int32_t> ids;
    for (int32_t i = 0; i < core.max_history_length + 5; ++i) {
        ids.push_back(tokenizer.encode_context("你").front());
    }
    check(session.fill(*slot, ids) == phono::engine::InferenceError::Ok,
          "oversized fill should be windowed instead of failing");
    check(slot->context_ids_len() <= core.max_history_length,
          "fill must keep history within max_history_length");
    check(slot->context_ids_len() >= target,
          "fill windowing must keep at least max_history_length - slack_interval ids");
    check(slot->history_seqlen() == 1 + slot->context_ids_len(),
          "windowed history seqlen must count BOS + retained ids");
    session.reset(*slot);
    ids.resize(core.max_history_length);
    check(session.fill(*slot, ids) == phono::engine::InferenceError::Ok &&
              slot->context_ids_len() == core.max_history_length,
          "evict only on overflow or generation");
    auto bos = slot->self_kv.snapshot_batch_slice(0, 0, 1);
    auto tail = slot->self_kv.snapshot_batch_slice(0, core.slack_interval + 2, target - 1);
    check(session.fill(*slot, {ids.front()}) == phono::engine::InferenceError::Ok, "sliding append");
    check(slot->context_ids_len() == target && slot->self_kv.snapshot_batch_slice(0, 0, 1) == bos &&
              slot->self_kv.snapshot_batch_slice(0, 1, target - 1) == tail,
          "eviction must retain raw KV");
    ids.resize(target - 1);
    check(session.replace_context(*slot, ids) == phono::engine::InferenceError::Ok &&
              slot->self_kv.snapshot_batch_slice(0, 1, target - 1) == tail,
          "truncate without recomputation");
}

} // namespace

int main() {
    if (auto path = env_or_null("PHONO_BOUNDARY_FIXTURE")) {
        auto resources = std::make_shared<phono::engine::Resources>(env_or_null("PHONO_TEST_MODEL_DIR"));
        const auto& weights = *resources;
        phono::engine::TermMemory memory(weights, {path, path});
        auto ctx = weights.tok.encode_context("北京");
        const auto all = memory.recall({}, pinyin_ids(weights.tok, {"bei", "jing", "da", "xue"}));
        const auto suffix = memory.recall(ctx, pinyin_ids(weights.tok, {"da", "xue"}));
        const auto abbr = memory.recall(ctx, pinyin_ids(weights.tok, {"d", "x"}));
        int width = weights.cfg.plan.term_width, d = 2 * width;
        check(all.size() == 5 * d && suffix.size() == 3 * d && suffix == abbr,
              "boundary span and dedup");
        for (int i = 0; i < 2; ++i)
            for (int j = width; j < d; ++j)
                check(suffix[d * (i + 1) + j] == all[d * (i + 3) + j],
                      "boundary must reuse full-word V");
        check(memory.recall({}, pinyin_ids(weights.tok, {"da", "xue"})).size() == d,
              "no independent suffix");
        phono::engine::TermMemory empty(weights, {});
        phono::engine::DynamicMemory user(resources);
        phono::engine::Encoder encoder(weights);
        auto pairs = weights.pairs("北京大学", "bei jing da xue");
        auto codes = encoder.encode(pairs);
        user.put(pairs, codes);
        auto full = pinyin_ids(weights.tok, {"bei", "jing", "da", "xue"});
        auto mixed = pinyin_ids(weights.tok, {"b", "jing", "d", "x"});
        auto tail = pinyin_ids(weights.tok, {"d", "x"});
        check(empty.recall({}, full, &user) == all && empty.recall({}, mixed, &user) == all,
              "dynamic-only full and mixed recall");
        check(empty.recall(ctx, tail, &user) == suffix && memory.recall(ctx, tail, &user) == suffix,
              "dynamic boundary and cross-source dedup");
        auto different = codes;
        different.back() ^= 1;
        user.put(pairs, different);
        auto overridden = empty.recall({}, full, &user);
        check(overridden != all && memory.recall({}, full, &user) == overridden,
              "same-span dynamic update takes priority");
        user.erase(pairs);
        check(memory.recall({}, full, &user) == all, "deleting a duplicate preserves static recall");
        std::thread writer([&] {
            for (int i = 0; i < 500; ++i) {
                user.put(pairs, codes);
                user.erase(pairs);
            }
        });
        for (int i = 0; i < 500; ++i) {
            auto hit = empty.recall(ctx, tail, &user);
            check(hit.size() == size_t(d) || hit == suffix, "concurrent recall sees a complete row");
        }
        writer.join();
        check(empty.recall({}, full, &user).size() == size_t(d), "dynamic delete");
        return 0;
    }
    const char* model_dir = env_or_null("PHONO_TEST_MODEL_DIR");
    if (model_dir == nullptr) {
        if (env_or_null("PHONO_REQUIRE_TEST_MODEL") != nullptr) {
            std::fprintf(stderr, "engine_tests: PHONO_TEST_MODEL_DIR is required\n");
            return 1;
        }
        std::printf("engine_tests: PHONO_TEST_MODEL_DIR unset, skipping model-based tests\n");
        return 77;
    }
    try {
        test_explicit_syllables_without_segmenter(model_dir);
        run(model_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "engine_tests: FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("engine_tests: all model-based tests passed\n");
    return 0;
}
