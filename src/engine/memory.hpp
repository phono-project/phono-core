#pragma once
#include "engine/codec.hpp"
#include <array>
#include <map>
#include <shared_mutex>
#include <unordered_map>
namespace phono::engine {
using Bytes = std::vector<uint8_t>;
class TermKeys {
  protected:
    const Resources& r;
    int stride;
    std::vector<std::string> syllables;
    explicit TermKeys(const Resources& resources);
    uint64_t pair(const uint8_t* row, int i) const;
    uint64_t key(int mode, const uint8_t* row, int n) const;
};

// Addresses of map nodes stay stable while unrelated entries are edited.
class DynamicMemory : private TermKeys {
    friend class TermMemory;
    friend class Lexicon;
    void put_locked(const Pairs& pairs, Bytes codes);
    void erase_locked(const Bytes& data);
    struct Bucket {
        using Rows = std::map<Bytes, Bytes>;
        Rows rows;
        std::array<std::unordered_map<uint64_t, std::vector<const Rows::value_type*>>, 3> index;
    };
    std::shared_ptr<const Resources> owner;
    mutable std::shared_mutex mutex;
    std::vector<Bucket> buckets;
    bool enabled = true;
    Bytes pack(const Pairs& pairs) const;

  public:
    explicit DynamicMemory(std::shared_ptr<const Resources> resources);
    bool compatible(const Resources& other) const;
    void put(const Pairs& pairs, Bytes codes);
    void erase(const Pairs& pairs);
    void clear();
    void enable(bool value);
};

// Per-length contiguous records keep row ids and offsets local to a bucket.
class TermMemory : private TermKeys {
    struct Bucket {
        std::vector<uint8_t> pairs;
        std::vector<uint8_t> codes;
        // Row offsets are local to this length. Keep only the bytes needed by this bucket.
        int row_bytes = 1;
        std::array<std::vector<uint8_t>, 3> order;
        size_t row(int mode, size_t index) const;
    };
    std::vector<Bucket> buckets;
    size_t entries = 0;
    size_t incompatible = 0;
    void load(const std::string& path);

  public:
    TermMemory(const Resources& resources, const std::vector<std::string>& paths);
    Floats recall(const Ids& context, const Ids& py, const DynamicMemory* user = nullptr) const;
    size_t skipped() const { return incompatible; }
    size_t size() const { return entries; }
};
} // namespace phono::engine
