#include "memory.hpp"
#include <algorithm>
#include <filesystem>
#include <sqlite3.h>
#include <numeric>
#include <mutex>
namespace phono::engine {
void TermMemory::load(const std::string& root) {
    auto info = core::verify_package(root, false).at("dictionary");
    if (info.at("schema_version") != "1.0" || info.at("database") != "dictionary.sqlite3" ||
        info.at("normalization") != "phono-full-pinyin-v1")
        throw std::runtime_error("dictionary contract");
    auto& codec = info.at("encoding");
    if (!codec.is_null() && codec.at("encoding_id") != r.cfg.encoding_id) {
        ++incompatible;
        return;
    }
    if (!codec.is_null() && codec != r.cfg.plan.codec)
        throw std::runtime_error("dictionary encoding mismatch; re-encode before model use");
    sqlite3* raw = nullptr;
    auto path = (std::filesystem::path(root) / "dictionary.sqlite3").string();
    for (auto suffix : {"-wal", "-shm", "-journal"})
        if (std::filesystem::exists(path + suffix))
            throw std::runtime_error("dictionary must be a closed snapshot");
    int rc = sqlite3_open_v2(path.c_str(), &raw, SQLITE_OPEN_READONLY, nullptr);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(raw, sqlite3_close);
    if (rc != SQLITE_OK)
        throw std::runtime_error("dictionary open");
    const auto& plan = r.cfg.plan;
    auto query = [raw](const char* sql) {
        sqlite3_stmt* s = nullptr;
        if (sqlite3_prepare_v2(raw, sql, -1, &s, nullptr) != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(raw));
        return std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>(s, sqlite3_finalize);
    };
    auto schema = query("SELECT type FROM pragma_table_list WHERE schema='main' AND name='entry'");
    if (sqlite3_step(schema.get()) != SQLITE_ROW ||
        std::string(reinterpret_cast<const char*>(sqlite3_column_text(schema.get(), 0))) != "table")
        throw std::runtime_error("entry must be a table");
    auto duplicates = query("SELECT 1 FROM entry GROUP BY surface COLLATE BINARY, reading COLLATE "
                            "BINARY HAVING COUNT(*)>1 LIMIT 1");
    if (sqlite3_step(duplicates.get()) != SQLITE_DONE)
        throw std::runtime_error("duplicate dictionary key");
    auto stmt = query("SELECT id,surface,reading,codes FROM entry ORDER BY id");
    auto s = stmt.get();
    int64_t count = 0, tokens = 0, encoded = 0, prev = 0;
    while ((rc = sqlite3_step(s)) == SQLITE_ROW) {
        ++count;
        if (sqlite3_column_type(s, 0) != SQLITE_INTEGER || sqlite3_column_int64(s, 0) <= prev)
            throw std::runtime_error("entry id/count");
        prev = sqlite3_column_int64(s, 0);
        auto text = [s](int col) {
            if (sqlite3_column_type(s, col) != SQLITE_TEXT)
                throw std::runtime_error("entry text");
            auto p = reinterpret_cast<const char*>(sqlite3_column_text(s, col));
            if (!p || !*p || std::strlen(p) != size_t(sqlite3_column_bytes(s, col)))
                throw std::runtime_error("invalid entry text");
            return std::string(p);
        };
        auto word = text(1), reading = text(2);
        auto n = 1 + std::count(reading.begin(), reading.end(), ' ');
        if (reading.front() == ' ' || reading.back() == ' ' || reading.find("  ") != reading.npos ||
            reading.find_first_not_of(" abcdefghijklmnopqrstuvwxyz") != reading.npos)
            throw std::runtime_error("reading");
        tokens += n;
        if (sqlite3_column_type(s, 3) == SQLITE_NULL)
            continue;
        if (codec.is_null() || n > plan.max_length || sqlite3_column_type(s, 3) != SQLITE_BLOB ||
            sqlite3_column_bytes(s, 3) != plan.bytes * n)
            throw std::runtime_error("codes");
        auto pairs = r.pairs(word, reading);
        if (pairs.size() != size_t(n))
            throw std::runtime_error("invalid encoded word");
        auto data = static_cast<const uint8_t*>(sqlite3_column_blob(s, 3));
        if (!data)
            throw std::runtime_error("empty blob");
        auto& b = buckets[n];
        for (auto id : pairs)
            for (int j = 0; j < stride; ++j)
                b.pairs.push_back(id >> (8 * j));
        if (plan.bits % 8)
            for (int j = 0; j < n; ++j)
                if (data[(j + 1) * plan.bytes - 1] >> (plan.bits % 8))
                    throw std::runtime_error("noncanonical padding");
        b.codes.insert(b.codes.end(), data, data + n * plan.bytes);
        encoded++;
        entries++;
    }
    if (rc != SQLITE_DONE || count != info.at("entry_count") || tokens != info.at("token_count") ||
        encoded != info.at("encoded_count"))
        throw std::runtime_error("dictionary counts");
}
// Little-endian mixed radix index. Current dictionary needs three bytes per pair.
uint64_t TermKeys::pair(const uint8_t* row, int i) const {
    uint64_t id = 0;
    std::memcpy(&id, row + size_t(i) * stride, stride);
    return id;
}
template <class Reading>
static uint64_t reading_key(int mode, int n, const std::vector<std::string>& syllables, Reading py) {
    if (mode == 1)
        return uint64_t(py(0)) * syllables.size() + (n > 1 ? py(1) : 0);
    uint64_t k = 0;
    for (int i = 0; i < std::min(4, n); ++i)
        k = k * 256 + uint8_t(syllables[py(i)].at(0));
    return k;
}
uint64_t TermKeys::key(int mode, const uint8_t* row, int n) const {
    if (mode == 0)
        return pair(row, 0) / syllables.size();
    return reading_key(mode, n, syllables, [&](int i) { return pair(row, i) % syllables.size(); });
}
size_t TermMemory::Bucket::row(int mode, size_t index) const {
    size_t id = 0;
    std::memcpy(&id, order[mode].data() + index * row_bytes, row_bytes);
    return id;
}
TermKeys::TermKeys(const Resources& resources) : r(resources) {
    auto& p = r.cfg.plan;
    stride = (std::bit_width(uint64_t(p.text) * p.pinyin - 1) + 7) / 8;
    for (int i = 0; i < p.pinyin; ++i)
        syllables.emplace_back(r.tok.pinyin_token(i));
}

DynamicMemory::DynamicMemory(std::shared_ptr<const Resources> resources)
    : TermKeys(*resources), owner(std::move(resources)), buckets(size_t(r.cfg.plan.max_length) + 1) {
}

bool DynamicMemory::compatible(const Resources& other) const {
    return r.cfg.encoding_id == other.cfg.encoding_id &&
           r.cfg.plan.max_length == other.cfg.plan.max_length;
}

Bytes DynamicMemory::pack(const Pairs& pairs) const {
    if (pairs.empty() || pairs.size() >= buckets.size())
        throw std::invalid_argument("invalid dynamic word");
    Bytes data;
    data.reserve(pairs.size() * stride);
    for (auto id : pairs)
        for (int j = 0; j < stride; ++j)
            data.push_back(id >> (8 * j));
    return data;
}

void DynamicMemory::put(const Pairs& pairs, Bytes codes) {
    std::unique_lock lock(mutex);
    put_locked(pairs, std::move(codes));
}

void DynamicMemory::put_locked(const Pairs& pairs, Bytes codes) {
    const auto& p = r.cfg.plan;
    auto data = pack(pairs);
    if (codes.size() != pairs.size() * p.bytes)
        throw std::invalid_argument("invalid dynamic codes");
    if (p.bits % 8)
        for (size_t i = p.bytes - 1; i < codes.size(); i += p.bytes)
            if (codes[i] >> (p.bits % 8))
                throw std::invalid_argument("noncanonical dynamic codes");
    auto& b = buckets[pairs.size()];
    auto [it, inserted] = b.rows.insert_or_assign(std::move(data), std::move(codes));
    if (!inserted)
        return;
    try {
        for (int m = 0; m < 3; ++m)
            b.index[m][key(m, it->first.data(), int(pairs.size()))].push_back(&*it);
    } catch (...) {
        for (int m = 0; m < 3; ++m) {
            auto pos = b.index[m].find(key(m, it->first.data(), int(pairs.size())));
            if (pos != b.index[m].end())
                std::erase(pos->second, &*it);
        }
        b.rows.erase(it);
        throw;
    }
}

void DynamicMemory::erase(const Pairs& pairs) {
    if (pairs.empty())
        return;
    auto data = pack(pairs);
    std::unique_lock lock(mutex);
    erase_locked(data);
}

void DynamicMemory::erase_locked(const Bytes& data) {
    const auto length = data.size() / stride;
    auto& b = buckets[length];
    auto row = b.rows.find(data);
    if (row == b.rows.end())
        return;
    for (int m = 0; m < 3; ++m) {
        auto pos = b.index[m].find(key(m, data.data(), int(length)));
        std::erase(pos->second, &*row);
        if (pos->second.empty())
            b.index[m].erase(pos);
    }
    b.rows.erase(row);
}

void DynamicMemory::clear() {
    std::unique_lock lock(mutex);
    for (auto& b : buckets) {
        for (auto& index : b.index)
            index.clear();
        b.rows.clear();
    }
}

void DynamicMemory::enable(bool value) {
    std::unique_lock lock(mutex);
    enabled = value;
}

TermMemory::TermMemory(const Resources& resources, const std::vector<std::string>& paths)
    : TermKeys(resources) {
    auto& p = r.cfg.plan;
    buckets.resize(size_t(p.max_length) + 1);
    for (auto& path : paths)
        load(path);
    for (int n = 1; n <= p.max_length; n++) {
        auto& b = buckets[n];
        size_t count = b.pairs.size() / stride / n;
        if (!count)
            continue;
        b.row_bytes = std::max<size_t>(1, (std::bit_width(count - 1) + 7) / 8);
        for (int mode = 0; mode < 3; ++mode) {
            if ((mode == 0 && n == 1) || (mode == 2 && n <= p.abbreviation_limit))
                continue;
            std::vector<size_t> idx(count);
            std::iota(idx.begin(), idx.end(), size_t{0});
            std::vector<uint64_t> keys(count);
            for (auto i : idx)
                keys[i] = key(mode, b.pairs.data() + i * n * stride, n);
            std::stable_sort(idx.begin(), idx.end(), [&](auto a, auto b) { return keys[a] < keys[b]; });
            auto& packed = b.order[mode];
            packed.resize(count * b.row_bytes);
            for (size_t i = 0; i < count; ++i)
                std::memcpy(packed.data() + i * b.row_bytes, &idx[i], b.row_bytes);
        }
    }
}
Floats TermMemory::recall(const Ids& context, const Ids& y, const DynamicMemory* user) const {
    std::shared_lock<std::shared_mutex> guard;
    if (user) {
        guard = std::shared_lock(user->mutex);
        if (!user->enabled) {
            guard.unlock();
            user = nullptr;
        }
    }
    auto& p = r.cfg.plan;
    int d = 2 * p.term_width;
    Floats mem(d); // Mandatory zero slot, including when retrieval is empty.

    int hits = 0;
    std::vector<const uint8_t*> matched;
    for (int n = p.max_length; n >= 1; n--) {
        auto& b = buckets[n];
        if (b.codes.empty() && (!user || user->buckets[n].rows.empty()))
            continue;
        for (int st = -std::min(n - 1, int(context.size())); st + n <= int(y.size()); st++) {
            int start = std::max(0, st), skip = start - st;
            bool abbr = std::any_of(y.begin() + start, y.begin() + st + n,
                                    [&](int i) { return r.cfg.initials[i]; });
            if (abbr && n <= p.abbreviation_limit)
                continue;
            int mode = skip ? 0 : abbr ? 2 : 1;
            uint64_t target = skip ? context[context.size() - skip]
                                   : reading_key(mode, n, syllables, [&](int i) { return y[st + i]; });
            matched.clear();
            // Both indexes share the same span checks, deduplication and budget.
            auto append = [&](const uint8_t* x, const uint8_t* codes) {
                int i = 0;
                for (; i < skip; i++)
                    if (int(pair(x, i) / p.pinyin) != context[context.size() - skip + i])
                        break;
                if (i != skip)
                    return true;
                for (; i < n; i++) {
                    int py = y[st + i], actual = pair(x, i) % p.pinyin;
                    if (r.cfg.initials[py]
                            ? (r.cfg.initials[actual] || !syllables[actual].starts_with(syllables[py]))
                            : py != actual)
                        break;
                }
                if (i < n)
                    return true;
                // Same spelling and reading at the same span contributes once.
                if (std::any_of(matched.begin(), matched.end(),
                                [&](auto p) { return std::equal(x, x + size_t(n) * stride, p); }))
                    return true;
                matched.push_back(x);
                if (++hits > p.max_hits || mem.size() / d + n - skip > size_t(p.max_tokens))
                    return false;
                // Boundary B: skip committed tokens only after encoding the whole word.
                for (i = skip; i < n; i++) {
                    auto offset = mem.size();
                    mem.resize(offset + d);
                    float* z = mem.data() + offset;
                    r.decode(codes + p.bytes * i, z);
                    r.term_positions.apply(z, st + i + 1, p.term_width);
                }
                return true;
            };
            if (user) {
                const auto& index = user->buckets[n].index[mode];
                auto found = index.find(target);
                if (found != index.end())
                    for (auto item : found->second)
                        if (!append(item->first.data(), item->second.data()))
                            return mem;
            }
            const size_t rows = b.order[mode].size() / b.row_bytes;
            auto row = [&](size_t i) { return b.pairs.data() + b.row(mode, i) * n * stride; };
            size_t lo = 0, hi = rows;
            while (lo < hi) {
                size_t mid = lo + (hi - lo) / 2;
                if (key(mode, row(mid), n) < target)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            for (size_t it = lo; it < rows; ++it) {
                auto x = row(it);
                if (key(mode, x, n) != target)
                    break;
                if (!append(x, b.codes.data() + p.bytes * b.row(mode, it) * n))
                    return mem;
            }
        }
    }
    return mem;
}
} // namespace phono::engine
