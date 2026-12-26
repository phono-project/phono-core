#include "config.hpp"
#include <picosha2.h>
#include <set>
#include <bit>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using nlohmann::json;

namespace phono::core {

namespace {

bool is_valid_ratio(double value) {
    return value > 0.0 && value <= 1.0;
}

} // namespace

const char* core_config_error_name(CoreConfigError error) {
    switch (error) {
    case CoreConfigError::Ok:
        return "ok";
    case CoreConfigError::InvalidJson:
        return "invalid_json";
    case CoreConfigError::UnsupportedSchemaVersion:
        return "unsupported_schema_version";
    case CoreConfigError::BeamSizeMismatch:
        return "beam_size_mismatch";
    case CoreConfigError::MaxContextLengthExceeded:
        return "max_context_length_exceeded";
    case CoreConfigError::MaxPinyinLengthInvalid:
        return "max_pinyin_length_invalid";
    case CoreConfigError::MaxHistoryLengthInvalid:
        return "max_history_length_invalid";
    case CoreConfigError::SlackInvalid:
        return "slack_interval_invalid";
    case CoreConfigError::MinAcceptContextInvalid:
        return "min_accept_context_invalid";
    case CoreConfigError::DecayInvalid:
        return "decay_config_invalid";
    }
    return "unknown";
}

const char* engine_config_error_name(EngineConfigError error) {
    switch (error) {
    case EngineConfigError::Ok:
        return "ok";
    case EngineConfigError::InvalidJson:
        return "invalid_json";
    case EngineConfigError::UnsupportedSchemaVersion:
        return "unsupported_schema_version";
    case EngineConfigError::InvalidTokenizerConfig:
        return "invalid_tokenizer_config";
    case EngineConfigError::InvalidSegmentMode:
        return "invalid_segment_mode";
    case EngineConfigError::MaxPinyinCharsInvalid:
        return "max_pinyin_chars_invalid";
    }
    return "unknown";
}

EngineConfigError parse_engine_config(const json& input, EngineConfig& out) {
    json object;
    if (input.is_string()) {
        try {
            object = json::parse(input.get<std::string>());
        } catch (...) {
            return EngineConfigError::InvalidJson;
        }
    } else if (input.is_object()) {
        object = input;
    } else {
        return EngineConfigError::InvalidJson;
    }

    EngineConfig candidate;
    try {
        if (object.value("schema_version", std::string()) != "1.0") {
            return EngineConfigError::UnsupportedSchemaVersion;
        }
        if (object.contains("dictionaries"))
            candidate.dictionaries = object.at("dictionaries").get<std::vector<std::string>>();
        const json tokenizer = object.value("tokenizer", json::object());
        if (!tokenizer.is_object())
            return EngineConfigError::InvalidTokenizerConfig;
        const json normalization = tokenizer.value("normalization", json::object());
        if (!normalization.is_object())
            return EngineConfigError::InvalidTokenizerConfig;

        candidate.tokenizer.normalization.lowercase_ascii =
            normalization.value("lowercase_ascii", candidate.tokenizer.normalization.lowercase_ascii);
        candidate.tokenizer.normalization.normalize_v_to_u =
            normalization.value("normalize_v_to_u", candidate.tokenizer.normalization.normalize_v_to_u);
        candidate.tokenizer.normalization.separators =
            normalization.value("separators", candidate.tokenizer.normalization.separators);
        candidate.tokenizer.use_segmenter =
            tokenizer.value("use_segmenter", candidate.tokenizer.use_segmenter);
        candidate.tokenizer.repair = tokenizer.value("repair", candidate.tokenizer.repair);
        candidate.tokenizer.max_pinyin_chars =
            tokenizer.value("max_pinyin_chars", candidate.tokenizer.max_pinyin_chars);
        const std::string mode = tokenizer.value("segment_mode", std::string("safe"));
        if (mode == "strict") {
            candidate.tokenizer.segment_mode = SegmentMode::Strict;
        } else if (mode == "safe") {
            candidate.tokenizer.segment_mode = SegmentMode::Safe;
        } else {
            return EngineConfigError::InvalidSegmentMode;
        }
    } catch (...) {
        return EngineConfigError::InvalidJson;
    }

    if (candidate.tokenizer.max_pinyin_chars <= 0) {
        return EngineConfigError::MaxPinyinCharsInvalid;
    }
    const auto& separators = candidate.tokenizer.normalization.separators;
    if (separators.empty() ||
        separators.find_first_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") !=
            std::string::npos) {
        return EngineConfigError::InvalidTokenizerConfig;
    }
    out = std::move(candidate);
    return EngineConfigError::Ok;
}

CoreConfig default_core_config(const ModelPackageConfig& model) {
    CoreConfig cfg;

    cfg.max_context_length = model.pre_model.max_seqlen - 1;
    cfg.max_pinyin_length = model.post_model.max_seqlen;
    // Respect smaller model windows without expanding the default on larger ones.
    const auto capacity = std::max<int32_t>(1, cfg.max_context_length - cfg.max_pinyin_length - 1);
    cfg.max_history_length = std::min(cfg.max_history_length, capacity);
    cfg.slack_interval = std::min(cfg.slack_interval, cfg.max_history_length - 1);
    return cfg;
}

CoreConfigError parse_core_config(const json& input, const ModelPackageConfig& model, CoreConfig& out) {
    json object;
    if (input.is_string()) {
        try {
            object = json::parse(input.get<std::string>());
        } catch (...) {
            return CoreConfigError::InvalidJson;
        }
    } else if (input.is_object()) {
        object = input;
    } else {
        return CoreConfigError::InvalidJson;
    }

    const int32_t pre_max = model.pre_model.max_seqlen;
    const int32_t post_max = model.post_model.max_seqlen;

    // Start from model-derived defaults so an absent key always yields a
    // value that is valid for this model, then overlay the supplied keys.
    CoreConfig candidate = default_core_config(model);
    try {
        if (object.value("schema_version", std::string()) != "1.0") {
            return CoreConfigError::UnsupportedSchemaVersion;
        }
        if (object.contains("beam_size") && (!object["beam_size"].is_number_integer() ||
                                             object["beam_size"] < 1 || object["beam_size"] > 256))
            return CoreConfigError::BeamSizeMismatch;
        candidate.beam_size = object.value("beam_size", candidate.beam_size);
        candidate.slack_interval = object.value("slack_interval", candidate.slack_interval);
        candidate.min_accept_context = object.value("min_accept_context", candidate.min_accept_context);
        candidate.max_context_length = object.value("max_context_length", candidate.max_context_length);
        candidate.max_history_length = object.value("max_history_length", candidate.max_history_length);
        candidate.max_pinyin_length = object.value("max_pinyin_length", candidate.max_pinyin_length);
        candidate.trial_ratio = object.value("trial_ratio", candidate.trial_ratio);
        candidate.decay_alpha = object.value("decay_alpha", candidate.decay_alpha);
        candidate.decay_lambda = object.value("decay_lambda", candidate.decay_lambda);
    } catch (...) {
        return CoreConfigError::InvalidJson;
    }

    if (candidate.beam_size <= 0 || candidate.beam_size > 256) {
        return CoreConfigError::BeamSizeMismatch;
    }
    if (candidate.max_context_length < 0 || candidate.max_context_length >= pre_max) {
        return CoreConfigError::MaxContextLengthExceeded;
    }
    if (candidate.max_pinyin_length <= 0 || candidate.max_pinyin_length > post_max) {
        return CoreConfigError::MaxPinyinLengthInvalid;
    }
    if (candidate.max_history_length <= 0 ||
        candidate.max_history_length > candidate.max_context_length ||
        candidate.max_history_length >= candidate.max_context_length - candidate.max_pinyin_length) {
        // max_history_length must stay strictly below
        // max_context_length - max_pinyin_length so that a full history window
        // plus a full pinyin window still fits before the committed text hits
        // the pre-model cache limit.
        return CoreConfigError::MaxHistoryLengthInvalid;
    }
    if (candidate.slack_interval < 0 || candidate.slack_interval >= candidate.max_history_length) {
        return CoreConfigError::SlackInvalid;
    }
    if (candidate.min_accept_context <= 0) {
        return CoreConfigError::MinAcceptContextInvalid;
    }
    if (!is_valid_ratio(candidate.trial_ratio) || candidate.decay_alpha < 0.0 ||
        candidate.decay_lambda < 0.0) {
        return CoreConfigError::DecayInvalid;
    }

    out = candidate;
    return CoreConfigError::Ok;
}

std::string ModelPackageConfig::resolve(const std::string& relative_path) const {
    fs::path p(relative_path);
    if (p.is_absolute()) {
        return p.string();
    }
    return (fs::path(package_root) / p).lexically_normal().string();
}

namespace {
void require(bool valid, const std::string& what) {
    if (!valid)
        throw std::runtime_error("invalid package: " + what);
}
std::string digest(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    picosha2::hash256_one_by_one hash;
    char buf[65536];
    while (in) {
        in.read(buf, sizeof buf);
        hash.process(buf, buf + in.gcount());
    }
    require(in.eof() && !in.bad(), "read " + file.string());
    hash.finish();
    return picosha2::get_hash_hex_string(hash);
}
} // namespace

json verify_package(const std::string& root, bool model) {
    auto path = fs::path(root) / "manifest.json";
    require(!fs::is_symlink(path) && fs::file_size(path) < 1048576, "manifest");
    std::ifstream in(path);
    auto j = json::parse(in);
    require(j.at("kind") == (model ? "model" : "dictionary") &&
                j.at("format_version") == (model ? "3.0" : "1.0"),
            "kind/version");
    require(j.at("revision").is_number_unsigned() && j.at("revision") > 0 && j.at("id").is_string() &&
                !j.at("id").get<std::string>().empty(),
            "identity");
    require(j.at("requires").is_array() && j.at("files").is_array(), "manifest");
    for (const auto& flag : j.at("requires"))
        require(model ? (flag == "retrieval-v2" || flag == "dynamic-w8a8-row")
                      : flag == "sqlite-entry-v1",
                "unsupported capability");
    std::set<std::string> seen;
    for (const auto& f : j.at("files")) {
        auto name = f.at("path").get<std::string>();
        require(!name.empty() && name.front() != '/' && name.back() != '/' &&
                    name.find("//") == name.npos &&
                    name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_.-/") == name.npos &&
                    seen.insert(name).second,
                "member");
        auto file = fs::path(root);
        for (const auto& part : fs::path(name)) {
            file /= part;
            require(part != "." && part != ".." && !fs::is_symlink(file), "unsafe member");
        }
        require(fs::is_regular_file(file) && f.at("size") == fs::file_size(file) &&
                    f.at("sha256") == digest(file),
                name);
    }
    size_t found = 0;
    for (auto& file : fs::recursive_directory_iterator(root)) {
        require(!file.is_symlink(), "linked member");
        if (file.is_directory())
            continue;
        const auto name = file.path().lexically_relative(root).generic_string();
        if (name == "manifest.json")
            continue;
        require(seen.contains(name), "unlisted member");
        ++found;
    }
    require(found == seen.size(), "missing member");
    if (!model)
        require(seen.contains("dictionary.sqlite3"), "missing database");
    return j;
}

ModelPackageConfig ModelPackageConfig::load(const std::string& package_root) {
    require(std::endian::native == std::endian::little, "requires little endian");
    ModelPackageConfig cfg;
    cfg.package_root = package_root;
    auto j = verify_package(package_root, true);
    cfg.model_version = j.at("id");
    cfg.model_format_version = "3.0";
    const auto& m = j.at("model");
    auto& rt = m.at("runtime");
    auto& p = cfg.plan;
    require(rt.at("backend") == "executorch-xnnpack" &&
                (rt.at("precision") == "w8a8" || rt.at("precision") == "f32") &&
                rt.at("lm_head") == "dynamic-w8a8-row" && m.at("term_memory").at("boundary") == "B",
            "runtime");
    auto number = [](const json& x, int lower = 1) {
        require(x.is_number_unsigned() && x.get<uint64_t>() <= INT32_MAX &&
                    x.get<uint64_t>() >= uint64_t(lower),
                "invalid dimension");
        return x.get<int>();
    };
    p.model_dim = number(rt.at("model_dim"));
    p.post_dim = number(rt.at("post_dim"));
    p.self_head = number(rt.at("self_head"));
    p.cross_head = number(rt.at("cross_head"));
    p.post_theta = rt.at("post_theta").get<float>();
    p.post_head = number(rt.at("post_head"));
    p.term_head = number(rt.at("term_head"));
    p.self_width = number(rt.at("self_width"));
    p.cross_width = number(rt.at("cross_width"));
    p.term_width = number(rt.at("term_width"));
    p.depth = number(rt.at("depth"));
    p.lanes = number(rt.at("lanes"));
    p.max_length = number(rt.at("max_length"));
    p.max_tokens = number(rt.at("max_tokens"));
    p.max_hits = number(rt.at("max_hits"));
    p.abbreviation_limit = number(rt.at("abbreviation_limit"), 0);
    p.text = number(rt.at("text"));
    p.pinyin = number(rt.at("pinyin"));
    p.chinese = number(rt.at("chinese"));

    auto& pre = cfg.pre_model;
    pre.max_seqlen = number(rt.at("max_context"));
    cfg.post_model.max_seqlen = number(rt.at("max_pinyin"));

    cfg.common.rope_theta = rt.at("theta").get<double>();
    require(cfg.common.rope_theta > 0 && p.lanes <= 64 && p.max_length >= 2 && p.max_tokens >= 4 &&
                pre.max_seqlen - 2 > cfg.post_model.max_seqlen && p.chinese < p.text &&
                p.self_width % p.self_head == 0 && p.cross_width % p.cross_head == 0 &&
                p.post_theta > 0 && p.cross_head % 2 == 0 && p.term_width % p.term_head == 0 &&
                !(p.self_head % 2 || p.post_head % 2 || p.term_head % 2),
            "dimensions");
    pre.decoder_layers = p.depth;
    pre.attn_dim = p.self_width;
    pre.mhsa_heads = p.self_width / p.self_head;
    auto& cache = m.at("cache");
    auto slots = [&](const char* key) {
        auto& ids = cache.at(key);
        require(ids.is_array() && !ids.empty(), key);
        std::vector<int32_t> v;
        for (auto& x : ids) {
            int i = number(x, 0);
            require(i < p.depth && (v.empty() || i > v.back()), key);
            v.push_back(i);
        }
        return v;
    };
    pre.self_kv_layers = slots("self");
    pre.cross_kv_layers = slots("pinyin");
    require(cache.at("keys") == "pre-rope" && slots("term").size() == 1, "cache");
    auto& codec = m.at("term_codec");
    p.codec = codec;
    require(codec.at("algorithm") == "bundled-kv-vrefine-v1" && codec.at("packing") == "lsb-first" &&
                codec.at("width") == p.term_width && codec.at("reading_exceptions").is_object(),
            "codec");
    auto stages = [&](const char* key, std::vector<int>& sizes) {
        int64_t total = 0;
        require(codec.at(key).is_array(), key);
        for (auto& x : codec.at(key)) {
            int n = number(x, 2);
            require(std::has_single_bit(unsigned(n)), key);
            total += n;
            require(total <= INT32_MAX / 2, key);
            sizes.push_back(n);
            p.bits += std::bit_width(unsigned(n - 1));
        }
        return total;
    };
    auto joint = stages("joint", p.joint), extra = stages("extra", p.extra);
    p.bytes = (p.bits + 7) / 8;
    require(joint && codec.at("bytes_per_token") == p.bytes, "stride");
    // ET tensor dimensions and flattened kernel offsets must fit signed indices.
    auto fits = [](std::initializer_list<int64_t> dims) {
        int64_t count = 1;
        for (auto d : dims) {
            count *= d;
            require(count <= INT32_MAX, "tensor capacity");
        }
    };
    fits({p.text, p.model_dim});
    fits({p.pinyin, p.post_dim});
    fits({p.pinyin, (p.chinese + 7LL) / 8});
    fits({joint, 2, p.term_width});
    fits({extra, p.term_width});
    fits({p.max_length, p.bytes});
    fits({p.max_length, int64_t(p.model_dim) + p.post_dim});
    fits({p.max_length, 2, p.term_width});
    fits({p.max_tokens, 2, p.term_width});
    fits({cfg.post_model.max_seqlen + 1, p.term_head});
    fits({cfg.post_model.max_seqlen + 1, p.post_head});
    fits({pre.max_seqlen, pre.max_seqlen});
    fits({pre.max_seqlen, pre.self_kv_slots(), 2, p.self_width, p.lanes});
    fits({pre.max_seqlen, p.model_dim});
    fits({p.lanes, p.model_dim});
    fits({cfg.post_model.max_seqlen, pre.cross_kv_slots(), 2, p.cross_width});
    std::map<std::string, std::string> files;
    for (auto& f : j.at("files"))
        files.emplace(f.at("path").get<std::string>(), f.at("sha256").get<std::string>());
    for (std::string name : {"pre_model", "post_model", "term_encoder", "pinyin_segment"}) {
        auto& prog = m.at("programs").at(name);
        auto path = "bins/" + name + ".pte";
        require(files.contains(path) && prog.at("path") == path && prog.at("contract") == "2.0" &&
                    prog.at("methods") ==
                        (name == "pre_model" ? json::array({"fill", "step"}) : json::array({"forward"})),
                name);
    }
    auto& vocab = m.at("vocabs");
    for (std::string name : {"chinese", "context", "pinyin", "pinyin_char"}) {
        auto path = "vocabs/" + name + "_vocab.txt";
        require(files.contains(path) && vocab.at("paths").at(name) == path, path);
    }
    require(vocab.at("bos") == p.text - 1 && vocab.at("normalization") == "phono-full-pinyin-v1",
            "vocabulary");
    cfg.initials.resize(p.pinyin);
    require(codec.at("initials").is_array(), "initials");
    for (auto& id : codec.at("initials"))
        cfg.initials.at(number(id, 0)) = true;
    auto tensor = [&](std::string name, std::string path, json shape, std::string dtype = "<f4") {
        auto& t = m.at("tensors").at(name);
        require(files.contains(path) && t.at("path") == path && t.at("shape") == shape &&
                    t.at("dtype") == dtype,
                name);
    };
    tensor("text", "bins/embeddings/text.f32le", {p.text, p.model_dim});
    tensor("pinyin", "bins/embeddings/pinyin.f32le", {p.pinyin, p.post_dim});
    tensor("joint", "bins/rvq/joint.f32le", {joint, 2 * p.term_width});
    tensor("v_refine", "bins/rvq/v_refine.f32le", {extra, p.term_width});
    tensor("scales", "bins/lm_head/scales.f32le", {p.chinese});
    tensor("weight", "bins/lm_head/weight.i8", {p.chinese, p.model_dim}, "i1");
    tensor("candidates", "bins/lm_head/candidates.u8", {p.pinyin, (p.chinese + 7LL) / 8}, "u1");
    auto layout = codec;
    layout.erase("encoding_id");
    std::string identity = "phono-full-pinyin-v1\n" + layout.dump();
    for (auto path : {"bins/term_encoder.pte", "bins/embeddings/text.f32le",
                      "bins/embeddings/pinyin.f32le", "bins/rvq/joint.f32le", "bins/rvq/v_refine.f32le",
                      "vocabs/context_vocab.txt", "vocabs/pinyin_vocab.txt"})
        identity += "\n" + files.at(path);
    cfg.encoding_id = picosha2::hash256_hex_string(identity);
    require(codec.at("encoding_id") == cfg.encoding_id, "encoding_id");
    cfg.segmenter.emplace();
    return cfg;
}
} // namespace phono::core
