#pragma once
#include "core/config.hpp"
#include "engine/rotary.hpp"
#include "core/tokenizer.hpp"
#include <executorch/extension/module/module.h>
#include <executorch/extension/threadpool/threadpool_guard.h>
#include <fstream>
#include <filesystem>
#include <cmath>
#include <initializer_list>
namespace phono::engine {
using SingleThread = executorch::extension::threadpool::NoThreadPoolGuard;
using Floats = std::vector<float>;
using Ids = std::vector<int32_t>;
template <class T>
std::vector<T> read_array(const core::ModelPackageConfig& cfg, const char* path, size_t count) {
    std::ifstream f(cfg.resolve(path), std::ios::binary);
    if (!f || std::filesystem::file_size(cfg.resolve(path)) != count * sizeof(T))
        throw std::runtime_error(path);
    std::vector<T> a(count);
    if (!f.read(reinterpret_cast<char*>(a.data()), count * sizeof(T)) || f.peek() != EOF)
        throw std::runtime_error(path);
    if constexpr (std::is_floating_point_v<T>)
        for (auto x : a)
            if (!std::isfinite(x))
                throw std::runtime_error(path);
    return a;
}
// Verify the planned upper bounds, not only the name of a PTE method.
void load_float_method(executorch::extension::Module& module, const char* name,
                       const std::vector<Ids>& inputs, const std::vector<Ids>& outputs);
using Pairs = std::vector<uint64_t>; // text id * pinyin vocabulary size + reading id
struct Stage {
    int count, width, bit;
    size_t base, norm;
    bool refine;
};
struct Resources {
    std::vector<Stage> stages;
    core::ModelPackageConfig cfg;
    core::Tokenizer tok;
    Rotary self_positions, post_positions, cross_positions, term_positions;
    Floats text, pinyin, joint, extra;
    explicit Resources(const std::string& root);
    Pairs pairs(const std::string& word, const std::string& reading) const;
    void decode(const uint8_t* codes, float* kv) const;
};
class Encoder {
    const Resources& weights;
    executorch::extension::Module term;
    Floats norms;

  public:
    explicit Encoder(const Resources& r);
    std::vector<uint8_t> encode(const Pairs& pairs);
};
} // namespace phono::engine
