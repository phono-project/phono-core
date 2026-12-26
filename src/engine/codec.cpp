#include "codec.hpp"
#include "core/utf8_util.hpp"
#include <executorch/extension/tensor/tensor.h>
#include <algorithm>
#include <limits>
namespace phono::engine {
void load_float_method(executorch::extension::Module& module, const char* name,
                       const std::vector<Ids>& inputs, const std::vector<Ids>& outputs) {
    auto meta = module.method_meta(name);
    if (!meta.ok() || meta->num_inputs() != inputs.size() || meta->num_outputs() != outputs.size())
        throw std::runtime_error(std::string("method signature: ") + name);
    auto check = [&](const auto& tensor, const Ids& shape) {
        if (!tensor.ok() || tensor->scalar_type() != executorch::aten::ScalarType::Float ||
            tensor->sizes().size() != shape.size() ||
            !std::equal(shape.begin(), shape.end(), tensor->sizes().begin()))
            throw std::runtime_error(std::string("tensor contract: ") + name);
    };
    for (size_t i = 0; i < inputs.size(); i++)
        check(meta->input_tensor_meta(i), inputs[i]);
    for (size_t i = 0; i < outputs.size(); i++)
        check(meta->output_tensor_meta(i), outputs[i]);
    if (module.load_method(name) != executorch::runtime::Error::Ok)
        throw std::runtime_error(name);
}
Resources::Resources(const std::string& root)
    : cfg(core::ModelPackageConfig::load(root)), tok(core::Tokenizer::from_config(cfg)),
      self_positions(cfg.pre_model.max_seqlen, cfg.plan.self_head, cfg.common.rope_theta),
      post_positions(cfg.post_model.max_seqlen + 1, cfg.plan.post_head, cfg.plan.post_theta),
      cross_positions(cfg.post_model.max_seqlen + 1, cfg.plan.cross_head, cfg.common.rope_theta),
      term_positions(cfg.post_model.max_seqlen + 1, cfg.plan.term_head, cfg.common.rope_theta) {
    auto& p = cfg.plan;
    if (tok.chinese_vocab_size() != p.chinese || tok.context_vocab_size() != p.text ||
        tok.pinyin_vocab_size() != p.pinyin)
        throw std::runtime_error("vocabulary size");
    text = read_array<float>(cfg, "bins/embeddings/text.f32le", p.text * p.model_dim);
    pinyin = read_array<float>(cfg, "bins/embeddings/pinyin.f32le", p.pinyin * p.post_dim);
    int bit = 0;
    size_t norm = 0;
    auto books = [&](const char* path, const std::vector<int>& sizes, bool refine) {
        size_t offset = 0;
        int d = refine ? p.term_width : 2 * p.term_width;
        for (int n : sizes) {
            stages.push_back({n, d, bit, offset, norm, refine});
            bit += std::bit_width(unsigned(n - 1));
            offset += size_t(n) * d;
            norm += n;
        }
        return read_array<float>(cfg, path, offset);
    };
    joint = books("bins/rvq/joint.f32le", p.joint, false);
    extra = books("bins/rvq/v_refine.f32le", p.extra, true);
}
Pairs Resources::pairs(const std::string& word, const std::string& reading) const {
    auto& p = cfg.plan;
    Pairs result;
    auto ids = tok.encode_exact(word);
    auto chars = core::utf8_split_chars(word);
    if (ids.empty() || ids.size() > size_t(p.max_length) || ids.size() != chars.size())
        return {};
    size_t start = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        auto end = reading.find(' ', start);
        auto py = reading.substr(start, end - start);
        auto y = tok.find_pinyin_id_exact(py);
        if (!y || ids[i] < 0 || ids[i] >= p.text - 1)
            return {};
        if (cfg.initials[*y]) {
            auto& ex = p.codec.at("reading_exceptions");
            if (!ex.contains(py) ||
                std::find(ex.at(py).begin(), ex.at(py).end(), chars[i]) == ex.at(py).end())
                return {};
        }
        result.push_back(uint64_t(ids[i]) * p.pinyin + *y);
        if (end == reading.npos)
            return i + 1 == ids.size() ? result : Pairs{};
        start = end + 1;
    }
    return {};
}
void Resources::decode(const uint8_t* codes, float* kv) const {
    int d = cfg.plan.term_width;
    std::fill_n(kv, 2 * d, 0.f);
    Floats delta(d);
    for (auto& s : stages) {
        unsigned id = 0;
        for (int j = 0; (1 << j) < s.count; ++j) {
            int b = s.bit + j;
            id |= ((codes[b / 8] >> (b % 8)) & 1) << j;
        }
        auto src = (s.refine ? extra : joint).data() + s.base + id * s.width;
        auto dst = s.refine ? delta.data() : kv;
        for (int j = 0; j < s.width; ++j)
            dst[j] += src[j];
    }
    for (int j = 0; j < d; ++j)
        kv[d + j] += delta[j];
}
Encoder::Encoder(const Resources& r) : weights(r), term(r.cfg.resolve("bins/term_encoder.pte")) {
    SingleThread guard;
    auto& p = r.cfg.plan;
    load_float_method(term, "forward", {{p.max_length, p.model_dim + p.post_dim}},
                      {{p.max_length, 2 * p.term_width}});
    for (auto& s : r.stages) {
        auto book = (s.refine ? r.extra : r.joint).data() + s.base;
        for (int j = 0; j < s.count; j++) {
            float n = 0;
            for (int k = 0; k < s.width; k++) {
                float a = book[j * s.width + k];
                n += a * a;
            }
            norms.push_back(n);
        }
    }
}
std::vector<uint8_t> Encoder::encode(const Pairs& pairs) {
    SingleThread guard;
    auto& p = weights.cfg.plan;
    int n = pairs.size(), w = p.model_dim + p.post_dim, h = p.term_width;
    if (n < 1 || n > p.max_length)
        throw std::invalid_argument("unencodable term");
    Floats input(n * w);
    for (int i = 0; i < n; ++i) {
        std::copy_n(weights.text.data() + (pairs[i] / p.pinyin) * p.model_dim, p.model_dim,
                    input.data() + i * w);
        std::copy_n(weights.pinyin.data() + (pairs[i] % p.pinyin) * p.post_dim, p.post_dim,
                    input.data() + i * w + p.model_dim);
    }
    auto t = executorch::extension::make_tensor_ptr({n, w}, input.data(),
                                                    executorch::aten::ScalarType::Float);
    auto out = term.execute("forward", {executorch::runtime::EValue(*t)});
    if (!out.ok() || out->size() != 1 || !out->at(0).isTensor())
        throw std::runtime_error("term encoder");
    auto v = out->at(0).toTensor();
    if (v.numel() != n * 2 * h || v.scalar_type() != executorch::aten::ScalarType::Float)
        throw std::runtime_error("term output");
    std::vector<uint8_t> codes(n * p.bytes);
    for (int t = 0; t < n; t++) {
        auto x = v.const_data_ptr<float>() + 2 * h * t;
        Floats residual(x, x + 2 * h), sum(h);
        for (size_t i = 0; i < weights.stages.size(); ++i) {
            auto& s = weights.stages[i];
            int d = s.width;
            if (i == p.joint.size())
                for (int k = 0; k < h; ++k)
                    residual[k] = x[h + k] - sum[k];
            auto book = (s.refine ? weights.extra : weights.joint).data() + s.base;
            float best = std::numeric_limits<float>::infinity();
            int id = -1;
            for (int j = 0; j < s.count; j++) {
                float dot[8] = {};
                for (int k = 0; k < d; k += 8)
                    for (int a = 0; a < 8 && k + a < d; a++)
                        dot[a] += book[j * d + k + a] * residual[k + a];
                float total = 0;
                for (float a : dot)
                    total += a;
                auto score = norms[s.norm + j] - 2 * total;
                if (score < best) {
                    best = score;
                    id = j;
                }
            }
            if (id < 0)
                throw std::runtime_error("nonfinite term output");
            for (int k = 0; k < d; k++)
                residual[k] -= book[id * d + k];
            if (!s.refine)
                for (int k = 0; k < h; k++)
                    sum[k] += book[id * d + h + k];
            for (int j = 0; (1 << j) < s.count; ++j) {
                int b = s.bit + j;
                codes[t * p.bytes + b / 8] |= ((id >> j) & 1) << (b % 8);
            }
        }
    }
    return codes;
}
} // namespace phono::engine
