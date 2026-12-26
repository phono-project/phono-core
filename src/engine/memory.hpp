#pragma once
#include "engine/codec.hpp"
#include <array>
namespace phono::engine {
// Per-length contiguous records keep row ids and offsets local to a bucket.
class TermMemory {
    struct Bucket {
        std::vector<uint8_t> pairs;
        std::vector<uint8_t> codes;
        // Row offsets are local to this length. Keep only the bytes needed by this bucket.
        int row_bytes = 1;
        std::array<std::vector<uint8_t>, 3> order;
        size_t row(int mode, size_t index) const;
    };
    std::vector<Bucket> buckets;
    int stride;
    const Resources& r;
    std::vector<std::string> syllables;
    size_t entries = 0;
    size_t incompatible = 0;
    uint64_t pair(const uint8_t* row, int i) const;
    uint64_t key(int mode, const uint8_t* row, int n) const;
    void load(const std::string& path);

  public:
    TermMemory(const Resources& resources, const std::vector<std::string>& paths);
    Floats recall(const Ids& context, const Ids& py) const;
    size_t skipped() const { return incompatible; }
    size_t size() const { return entries; }
};
} // namespace phono::engine
