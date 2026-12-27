#pragma once
#include "engine/memory.hpp"
#include "phono_api.h"
#include <mutex>
#include <sqlite3.h>

namespace phono::engine {
struct StorageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One owner serializes SQLite access. Neither ET nor client callbacks execute
// under this mutex. Recall only takes DynamicMemory's shared lock.
class Lexicon {
    std::unique_ptr<sqlite3, decltype(&sqlite3_close_v2)> db{nullptr, sqlite3_close_v2};
    std::mutex mutex;
    std::shared_ptr<const Resources> resources;
    std::shared_ptr<DynamicMemory> memory;
    std::unique_ptr<Encoder> encoder;
    bool running = false;
    bool rebuilding = false;
    phono_lexicon_progress counts{};
    void recount();
    void activate_if_ready();

  public:
    explicit Lexicon(const char* path);
    void apply(const phono_lexicon_change* changes, size_t count);
    nlohmann::json list(int64_t after, int limit);
    nlohmann::json lookup(const char* word, const char* reading);
    nlohmann::json info();
    std::shared_ptr<DynamicMemory> index();
    phono_status bind(std::shared_ptr<const Resources> model);
    phono_status encode(int batch, phono_progress_fn progress, phono_cancel_fn cancel, void* data);
};
} // namespace phono::engine
