#include "context/context.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace phono::context {

void Context::append_context_ids(const int32_t* ids, int32_t n) {
    if (n < 0) {
        throw std::invalid_argument("Context::append_context_ids: negative count");
    }
    if (ids_len_ + n > ids_capacity_) {
        throw std::out_of_range(
            "Context::append_context_ids: context-id capacity exceeded (context text "
            "longer than the pre-model max_seqlen)");
    }
    for (int32_t i = 0; i < n; ++i) {
        ids_ptr_[ids_len_ + i] = ids[i];
    }
    ids_len_ += n;
}

void Context::truncate_context_ids(int32_t n) {
    if (n < 0 || n > ids_len_) {
        throw std::out_of_range("Context::truncate_context_ids: length out of bounds");
    }
    ids_len_ = n;
    current_position_ = std::min(current_position_, 1 + n);
    history_seqlen_ = std::min(history_seqlen_, 1 + n);
}

void Context::shift_cached_tokens(int32_t discarded, int32_t retained) {
    for (int32_t batch = 0; batch < self_kv.batch_size(); ++batch) {
        self_kv.shift_batch_tokens(batch, discarded, retained);
    }
}

// Move ids and raw K/V in lockstep. Position zero is always the original BOS.
void Context::retain(int32_t discarded, int32_t retained) {
    if (discarded < 0 || retained < 0 || discarded > ids_len_ - retained)
        throw std::out_of_range("context retention");
    if (discarded) {
        shift_cached_tokens(discarded, retained);
        std::move(ids_ptr_ + discarded, ids_ptr_ + discarded + retained, ids_ptr_);
    }
    truncate_context_ids(retained);
}

int Context::snapshot_window(std::span<const int32_t> ids, const core::CoreConfig& cfg) const {
    const int cap = cfg.max_history_length;
    if (!has_history() || ids_len_ < cap - cfg.slack_interval || ids.size() < size_t(cap))
        return 0;
    // Search at most one slack interval. Prefer an unchanged suffix over
    // interpreting repeated text as newly committed tokens.
    for (int length = ids_len_; length <= cap; ++length) {
        if (std::equal(ids_ptr_, ids_ptr_ + ids_len_, ids.end() - length))
            return length;
    }
    return 0;
}

void Context::clear() {

    self_kv.zero_();
    ids_len_ = 0;
    current_position_ = 0;
    history_seqlen_ = 0;
}

ContextManager::ContextManager(const core::ModelPackageConfig& cfg, size_t num_contexts,
                               const core::CoreConfig& core_config)
    : cfg_(cfg), core_config_(core_config) {
    if (num_contexts == 0) {
        throw std::invalid_argument("ContextManager: num_contexts must be > 0");
    }
    const int32_t B = 1;
    const int32_t pre_max = cfg.pre_model.max_seqlen;
    const int32_t n = static_cast<int32_t>(num_contexts);

    // One contiguous zeroed allocation with the context index as the leading
    // dimension. Every Context is a view into it.
    stacked_pre_self_kv_ =
        make_zero_persistent_tensor({n, cfg.pre_model.self_kv_slots(), 2, B, pre_max,
                                     cfg.pre_model.mhsa_heads, cfg.pre_model.self_head_dim()});

    max_ids_ = static_cast<size_t>(core_config_.max_context_length);
    stacked_ids_.assign(num_contexts * max_ids_, 0);
    protected_slots_.assign(num_contexts, false);
    last_access_.assign(num_contexts, std::chrono::steady_clock::now());

    contexts_.reserve(num_contexts);
    for (size_t i = 0; i < num_contexts; ++i) {
        contexts_.push_back(make_context(i));
    }
}

Context ContextManager::make_context(size_t index) {
    const int32_t B = 1;
    const int32_t pre_max = cfg_.pre_model.max_seqlen;
    const int64_t pre_layers = cfg_.pre_model.self_kv_slots();
    const int64_t pre_heads = cfg_.pre_model.mhsa_heads;
    const int64_t pre_hd = cfg_.pre_model.self_head_dim();
    const int64_t pre_stride = pre_layers * 2 * B * pre_max * pre_heads * pre_hd;
    Context c;
    c.self_kv = stacked_pre_self_kv_.view(static_cast<int64_t>(index) * pre_stride,
                                          {cfg_.pre_model.self_kv_slots(), 2, B, pre_max,
                                           cfg_.pre_model.mhsa_heads, cfg_.pre_model.self_head_dim()});
    c.ids_ptr_ = stacked_ids_.data() + static_cast<int64_t>(index) * static_cast<int64_t>(max_ids_);
    c.ids_capacity_ = static_cast<int32_t>(max_ids_);
    return c;
}

Context& ContextManager::get_context_by_id(int32_t id) {
    if (id < 0 || static_cast<size_t>(id) >= contexts_.size()) {
        throw std::out_of_range("ContextManager::get_context_by_id: id out of range");
    }
    return contexts_[static_cast<size_t>(id)];
}

const Context& ContextManager::get_context_by_id(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= contexts_.size()) {
        throw std::out_of_range("ContextManager::get_context_by_id: id out of range");
    }
    return contexts_[static_cast<size_t>(id)];
}

Context* ContextManager::get_context_by_full_matching(const std::vector<int32_t>& token_ids) {
    for (auto& ctx : contexts_) {
        const int32_t len = ctx.context_ids_len();
        if (len == static_cast<int32_t>(token_ids.size()) &&
            (token_ids.empty() ||
             std::equal(ctx.context_ids(), ctx.context_ids() + len, token_ids.begin()))) {
            return &ctx;
        }
    }
    return nullptr;
}

const Context*
ContextManager::get_context_by_full_matching(const std::vector<int32_t>& token_ids) const {
    for (const auto& ctx : contexts_) {
        const int32_t len = ctx.context_ids_len();
        if (len == static_cast<int32_t>(token_ids.size()) &&
            (token_ids.empty() ||
             std::equal(ctx.context_ids(), ctx.context_ids() + len, token_ids.begin()))) {
            return &ctx;
        }
    }
    return nullptr;
}

size_t ContextManager::trial_capacity() const {
    const size_t capacity =
        static_cast<size_t>(std::ceil(static_cast<double>(contexts_.size()) * core_config_.trial_ratio));
    return std::max<size_t>(1, std::min(capacity, contexts_.size()));
}

double ContextManager::slot_value(size_t index) const {
    const double length = static_cast<double>(std::max<int32_t>(1, contexts_[index].context_ids_len()));
    const double age = std::chrono::duration<double>( // second
                           std::chrono::steady_clock::now() - last_access_[index])
                           .count();
    return std::pow(length, core_config_.decay_alpha) * std::exp(-core_config_.decay_lambda * age);
}

size_t ContextManager::weakest_slot(bool trial_only, size_t excluded) const {
    size_t selected = contexts_.size();
    double selected_value = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < contexts_.size(); ++i) {
        if (i == excluded || contexts_[i].empty() || (trial_only && protected_slots_[i])) {
            continue;
        }
        const double value = slot_value(i);
        if (value < selected_value) {
            selected = i;
            selected_value = value;
        }
    }
    return selected;
}

void ContextManager::touch_slot(size_t index, bool promote) {
    if (promote && !protected_slots_[index]) {
        size_t protected_count = 0;
        for (bool is_protected : protected_slots_)
            protected_count += is_protected ? 1 : 0;
        const size_t protected_capacity = contexts_.size() - trial_capacity();
        if (protected_capacity > 0 && protected_count >= protected_capacity) {
            size_t demoted = contexts_.size();
            double demoted_value = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < contexts_.size(); ++i) {
                if (i != index && protected_slots_[i]) {
                    const double value = slot_value(i);
                    if (value < demoted_value) {
                        demoted = i;
                        demoted_value = value;
                    }
                }
            }
            if (demoted < contexts_.size()) {
                protected_slots_[demoted] = false;
            }
        }
        if (protected_capacity > 0)
            protected_slots_[index] = true;
    }
    last_access_[index] = std::chrono::steady_clock::now();
}

size_t ContextManager::choose_replacement_slot() {
    for (size_t i = 0; i < contexts_.size(); ++i) {
        if (contexts_[i].empty()) {
            return i;
        }
    }

    const size_t trial = weakest_slot(true, contexts_.size());
    return trial < contexts_.size() ? trial : weakest_slot(false, contexts_.size());
}

Context* ContextManager::get_context_auto(const std::vector<int32_t>& token_ids) {
    std::span<const int32_t> target_ids(token_ids);
    if (!target_ids.empty() && target_ids.front() == cfg_.plan.text - 1)
        target_ids = target_ids.subspan(1);
    const int cap = core_config_.max_history_length;
    if (target_ids.size() >= size_t(cap)) {
        // Select before truncating. A previous slide can leave an intact
        // cache anywhere in the last window, even for a fixed-size snapshot.
        size_t best = contexts_.size();
        int reused = 0, added = cap;
        for (size_t i = 0; i < contexts_.size(); ++i) {
            int window = contexts_[i].snapshot_window(target_ids, core_config_);
            int length = contexts_[i].context_ids_len();
            if (window && (length > reused || (length == reused && window - length < added))) {
                best = i;
                reused = length;
                added = window - length;
            }
        }
        if (best != contexts_.size()) {
            touch_slot(best, true);
            return &contexts_[best];
        }
        if (target_ids.size() > size_t(cap))
            target_ids = target_ids.last(cap - core_config_.slack_interval);
    }

    const int32_t target_len = static_cast<int32_t>(target_ids.size());
    int best_prefix = -1;
    int best_prefix_len = -1;
    for (size_t i = 0; i < contexts_.size(); ++i) {
        const Context& ctx = contexts_[i];
        const int32_t slot_len = ctx.context_ids_len();
        if (slot_len == 0 && target_len != 0) {
            continue;
        }
        const int32_t prefix_length = std::min(slot_len, target_len);
        int32_t common = 0;
        while (common < prefix_length &&
               ctx.context_ids()[common] == target_ids[static_cast<size_t>(common)]) {
            ++common;
        }
        if (common > 0 && common > best_prefix_len) {
            best_prefix = static_cast<int>(i);
            best_prefix_len = common;
        }
    }

    struct Match {
        int slot = -1;
        int offset = 0;
        int length = 0;
    } best;

    for (size_t i = 0; i < contexts_.size(); ++i) {
        const Context& ctx = contexts_[i];
        const int32_t slot_len = ctx.context_ids_len();
        for (int offset = 1; offset < slot_len; ++offset) {
            const int length = std::min(target_len, slot_len - offset);
            int common = 0;
            while (common < length &&
                   ctx.context_ids()[offset + common] == target_ids[static_cast<size_t>(common)]) {
                ++common;
            }
            if (common >= core_config_.min_accept_context &&
                (common > best.length || (common == best.length && offset < best.offset))) {
                best = Match{static_cast<int>(i), offset, common};
            }
        }
    }

    // Prefer a larger slack shift when it preserves a reusable match. This
    // avoids repeatedly moving one token in a sliding input window.
    if (core_config_.slack_interval > 1 && best.slot >= 0 && best.offset < core_config_.slack_interval) {
        for (size_t i = 0; i < contexts_.size(); ++i) {
            const Context& ctx = contexts_[i];
            const int32_t slot_len = ctx.context_ids_len();
            for (int offset = core_config_.slack_interval; offset < slot_len; ++offset) {
                const int length = std::min(target_len, slot_len - offset);
                int common = 0;
                while (common < length &&
                       ctx.context_ids()[offset + common] == target_ids[static_cast<size_t>(common)]) {
                    ++common;
                }
                if (common >= core_config_.min_accept_context && common >= best.length) {
                    best = Match{static_cast<int>(i), offset, common};
                }
            }
        }
    }

    if (best_prefix >= 0 && best_prefix_len >= best.length) {
        Context& ctx = contexts_[static_cast<size_t>(best_prefix)];
        ctx.truncate_context_ids(best_prefix_len);
        ctx.set_history_seqlen(1 + best_prefix_len);
        ctx.set_current_position(1 + best_prefix_len);
        touch_slot(static_cast<size_t>(best_prefix), true);
        return &ctx;
    }

    size_t selected;
    if (best.slot >= 0) {
        selected = static_cast<size_t>(best.slot);
        Context& ctx = contexts_[selected];
        ctx.retain(best.offset, best.length);
        touch_slot(selected, true);
    } else {
        selected = choose_replacement_slot();
        contexts_[selected].clear();
        protected_slots_[selected] = false;
        touch_slot(selected, false);
    }

    return &contexts_[selected];
}

} // namespace phono::context
