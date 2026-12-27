#include "engine/lexicon.hpp"
#include <algorithm>
#include <uni_algo/conv.h>

namespace phono::engine {
namespace {
using Json = nlohmann::json;

void execute(sqlite3* db, const char* sql) {
    if (sqlite3_exec(db, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
        throw StorageError(sqlite3_errmsg(db));
}

struct Transaction {
    sqlite3* db;
    explicit Transaction(sqlite3* db) : db(db) { execute(db, "BEGIN IMMEDIATE"); }
    void commit() {
        execute(db, "COMMIT");
        db = nullptr;
    }
    ~Transaction() {
        if (db)
            sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr);
    }
};

class Statement {
    sqlite3* db;
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> stmt{nullptr, sqlite3_finalize};
    void check(int code) {
        if (code != SQLITE_OK)
            throw StorageError(sqlite3_errmsg(db));
    }

  public:
    Statement(sqlite3* db, const char* sql) : db(db) {
        sqlite3_stmt* raw = nullptr;
        check(sqlite3_prepare_v2(db, sql, -1, &raw, nullptr));
        stmt.reset(raw);
    }
    void bind(int i, const char* s) { check(sqlite3_bind_text(stmt.get(), i, s, -1, SQLITE_TRANSIENT)); }
    void bind(int i, int64_t n) { check(sqlite3_bind_int64(stmt.get(), i, n)); }
    void bind(int i, const Bytes& bytes) {
        if (bytes.empty())
            check(sqlite3_bind_null(stmt.get(), i));
        else
            check(sqlite3_bind_blob64(stmt.get(), i, bytes.data(), bytes.size(), SQLITE_TRANSIENT));
    }
    bool next() {
        int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_ROW)
            return true;
        if (rc != SQLITE_DONE)
            throw StorageError(sqlite3_errmsg(db));
        return false;
    }
    void reset() { check(sqlite3_reset(stmt.get())); }
    void run() {
        if (next())
            throw StorageError("unexpected result");
        reset();
    }
    int64_t number(int i) { return sqlite3_column_int64(stmt.get(), i); }
    std::string text(int i) {
        auto value = reinterpret_cast<const char*>(sqlite3_column_text(stmt.get(), i));
        if (!value || std::strlen(value) != size_t(sqlite3_column_bytes(stmt.get(), i)))
            throw StorageError("invalid lexicon text");
        return value;
    }
    Bytes codes(int i) {
        auto value = static_cast<const uint8_t*>(sqlite3_column_blob(stmt.get(), i));
        if (!value)
            return {};
        return Bytes(value, value + sqlite3_column_bytes(stmt.get(), i));
    }
    int64_t scalar() {
        if (!next())
            throw StorageError("missing lexicon metadata");
        return number(0);
    }
};

void validate_key(const char* word, const char* reading) {
    if (!word || !*word || !reading || !*reading || !una::is_valid_utf8(std::string_view(word)))
        throw std::invalid_argument("invalid lexicon key");
    std::string_view py(reading);
    if (py.front() == ' ' || py.back() == ' ' || py.find("  ") != py.npos ||
        py.find_first_not_of(" abcdefghijklmnopqrstuvwxyz") != py.npos)
        throw std::invalid_argument("use space-separated lowercase full pinyin");
}

Json entry(Statement& q) {
    return {{"id", q.number(0)},
            {"surface", q.text(1)},
            {"reading", q.text(2)},
            {"frequency", q.number(3)},
            {"state", q.text(4)}};
}

constexpr auto columns =
    "SELECT id,surface,reading,frequency,"
    "CASE WHEN unsupported THEN 'unsupported' WHEN codes IS NULL THEN 'pending' ELSE 'encoded' END";

struct Work {
    int64_t id;
    std::string word, reading;
    Pairs pairs;
    Bytes codes;
};
} // namespace

Lexicon::Lexicon(const char* path) {
    sqlite3* raw = nullptr;
    int rc = sqlite3_open_v2(path, &raw, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr);
    db.reset(raw);
    if (rc != SQLITE_OK)
        throw StorageError(raw ? sqlite3_errmsg(raw) : "cannot open lexicon");
    // This is a private writable store, never an installed dictionary snapshot.
    execute(raw, "PRAGMA locking_mode=EXCLUSIVE");
    Transaction tx(raw);
    auto version = Statement(raw, "PRAGMA user_version").scalar();
    if (!version && !Statement(raw, "SELECT COUNT(*) FROM sqlite_schema").scalar()) {
        execute(raw, R"(
            CREATE TABLE metadata(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                encoding_id TEXT NOT NULL, max_length INTEGER NOT NULL);
            INSERT INTO metadata VALUES(1,'',0);
            CREATE TABLE entry(
                id INTEGER PRIMARY KEY AUTOINCREMENT, surface TEXT NOT NULL, reading TEXT NOT NULL,
                frequency INTEGER NOT NULL CHECK(frequency>0), codes BLOB,
                unsupported INTEGER NOT NULL DEFAULT 0 CHECK(unsupported IN (0,1)),
                CHECK(unsupported=0 OR codes IS NULL), UNIQUE(surface,reading)
            ) STRICT;
            CREATE INDEX pending ON entry(id) WHERE codes IS NULL AND unsupported=0;
            PRAGMA application_id=1346916174;
            PRAGMA user_version=1;
        )");
    } else if (version != 1 || Statement(raw, "PRAGMA application_id").scalar() != 1346916174) {
        throw StorageError("not a supported Phono user lexicon");
    }
    recount();
    tx.commit();
}

void Lexicon::recount() {
    Statement q(db.get(), "SELECT count(*), count(codes), coalesce(sum(unsupported),0) FROM entry");
    q.next();
    counts = {q.number(0), q.number(1), q.number(2), q.number(0) - q.number(1) - q.number(2)};
}

void Lexicon::activate_if_ready() {
    if (rebuilding && !counts.pending) {
        memory->enable(true);
        rebuilding = false;
    }
}

void Lexicon::apply(const phono_lexicon_change* changes, size_t count) {
    std::lock_guard lock(mutex);
    auto* sql = db.get();
    Transaction tx(sql);
    Statement get(sql, "SELECT codes IS NOT NULL,unsupported FROM entry WHERE surface=? AND reading=?");
    Statement remove(sql, "DELETE FROM entry WHERE surface=? AND reading=?");
    Statement put(sql, R"(INSERT INTO entry(surface,reading,frequency) VALUES(?,?,?)
        ON CONFLICT(surface,reading) DO UPDATE SET frequency=excluded.frequency +
            CASE WHEN ? THEN entry.frequency ELSE 0 END)");
    auto updated = counts;
    std::vector<Bytes> removed;
    for (size_t i = 0; i < count; ++i) {
        const auto& change = changes[i];
        validate_key(change.surface, change.reading);
        const bool deleting = change.op == PHONO_LEXICON_REMOVE;
        if (!deleting &&
            ((change.op != PHONO_LEXICON_SET && change.op != PHONO_LEXICON_ADD) || change.frequency <= 0))
            throw std::invalid_argument("invalid lexicon change");
        get.bind(1, change.surface);
        get.bind(2, change.reading);
        if (get.next()) {
            if (deleting) {
                --updated.total;
                if (get.number(0)) {
                    --updated.encoded;
                    if (resources)
                        removed.push_back(memory->pack(resources->pairs(change.surface, change.reading)));
                } else if (get.number(1))
                    --updated.unsupported;
                else
                    --updated.pending;
            }
        } else if (!deleting) {
            ++updated.total;
            ++updated.pending;
        }
        get.reset();
        auto& stmt = deleting ? remove : put;
        stmt.bind(1, change.surface);
        stmt.bind(2, change.reading);
        if (!deleting) {
            stmt.bind(3, change.frequency);
            stmt.bind(4, int64_t(change.op == PHONO_LEXICON_ADD));
        }
        stmt.run();
    }
    tx.commit();
    counts = updated;
    if (!removed.empty()) {
        std::unique_lock write(memory->mutex);
        for (const auto& key : removed)
            memory->erase_locked(key);
    }
    activate_if_ready();
}

Json Lexicon::list(int64_t after, int limit) {
    std::lock_guard lock(mutex);
    Statement q(db.get(), (std::string(columns) + " FROM entry WHERE id>? ORDER BY id LIMIT ?").c_str());
    q.bind(1, after);
    q.bind(2, limit);
    Json page = Json::array();
    while (q.next())
        page.push_back(entry(q));
    return page;
}

Json Lexicon::lookup(const char* word, const char* reading) {
    validate_key(word, reading);
    std::lock_guard lock(mutex);
    Statement q(db.get(),
                (std::string(columns) + ",codes FROM entry WHERE surface=? AND reading=?").c_str());
    q.bind(1, word);
    q.bind(2, reading);
    if (!q.next())
        return nullptr;
    auto result = entry(q);
    if (result["state"] == "encoded") {
        result["codes"] = q.codes(5);
        Statement meta(db.get(), "SELECT encoding_id FROM metadata");
        if (!meta.next())
            throw StorageError("missing encoding identity");
        result["encoding_id"] = meta.text(0);
    }
    return result;
}

Json Lexicon::info() {
    std::lock_guard lock(mutex);
    Statement q(db.get(), "SELECT encoding_id FROM metadata");
    if (!q.next())
        throw StorageError("missing encoding identity");
    return {{"schema_version", "1.0"},
            {"encoding_id", q.text(0)},
            {"total", counts.total},
            {"encoded", counts.encoded},
            {"unsupported", counts.unsupported},
            {"pending", counts.pending},
            {"running", running},
            {"ready", bool(memory) && !rebuilding}};
}

std::shared_ptr<DynamicMemory> Lexicon::index() {
    std::lock_guard lock(mutex);
    if (!memory)
        throw std::invalid_argument("bind a model first");
    return memory;
}

phono_status Lexicon::bind(std::shared_ptr<const Resources> model) {
    std::lock_guard lock(mutex);
    if (running)
        return PHONO_BUSY;
    if (resources == model && memory)
        return PHONO_OK;
    auto next = std::make_shared<DynamicMemory>(model);
    auto* sql = db.get();
    Transaction tx(sql);
    Statement meta(sql, "SELECT encoding_id,max_length FROM metadata WHERE singleton=1");
    if (!meta.next())
        throw StorageError("missing encoding identity");
    const bool mismatch =
        meta.text(0) != model->cfg.encoding_id || meta.number(1) != model->cfg.plan.max_length;
    meta.reset();
    if (mismatch) {
        execute(sql, "UPDATE entry SET codes=NULL, unsupported=0");
        Statement update(sql, "UPDATE metadata SET encoding_id=?,max_length=?");
        update.bind(1, model->cfg.encoding_id.c_str());
        update.bind(2, model->cfg.plan.max_length);
        update.run();
    } else {
        Statement q(sql, "SELECT surface,reading,codes FROM entry WHERE codes IS NOT NULL ORDER BY id");
        while (q.next())
            next->put(model->pairs(q.text(0), q.text(1)), q.codes(2));
    }
    tx.commit();
    if (mismatch)
        counts = {counts.total, 0, 0, counts.total};
    if (memory)
        memory->enable(false);
    encoder.reset();
    resources = std::move(model);
    memory = std::move(next);
    rebuilding = counts.pending != 0;
    memory->enable(!rebuilding);
    return PHONO_OK;
}

phono_status Lexicon::encode(int batch, phono_progress_fn progress, phono_cancel_fn cancel, void* data) {
    {
        std::lock_guard lock(mutex);
        if (running)
            return PHONO_BUSY;
        if (!memory)
            throw std::invalid_argument("bind a model first");
        running = true;
    }
    struct Finish {
        Lexicon& self;
        bool armed = true;
        ~Finish() {
            if (!armed)
                return;
            std::lock_guard lock(self.mutex);
            self.running = false;
        }
    } finish{*this};
    auto* sql = db.get();
    for (;;) {
        std::vector<Work> work;
        phono_lexicon_progress snapshot;
        {
            std::lock_guard lock(mutex);
            snapshot = counts;
            Statement q(sql, "SELECT id,surface,reading FROM entry WHERE codes IS NULL AND unsupported=0 "
                             "ORDER BY id LIMIT ?");
            q.bind(1, batch);
            while (q.next())
                work.push_back({q.number(0), q.text(1), q.text(2), {}, {}});
        }
        // Callers may edit the database even between the read and write of a batch.
        if (progress)
            progress(&snapshot, data);
        if (work.empty()) {
            std::lock_guard lock(mutex);
            if (!counts.pending) {
                // An edit after this check must be able to start another worker.
                running = false;
                finish.armed = false;
                return PHONO_OK;
            }
            continue;
        }
        for (auto& item : work) {
            if (cancel && cancel(data))
                return PHONO_CANCELLED;
            item.pairs = resources->pairs(item.word, item.reading);
            if (item.pairs.empty())
                continue;
            if (!encoder)
                encoder = std::make_unique<Encoder>(*resources);
            item.codes = encoder->encode(item.pairs);
        }
        if (cancel && cancel(data))
            return PHONO_CANCELLED;
        std::lock_guard lock(mutex);
        Transaction tx(sql);
        // Keys are immutable. AUTOINCREMENT prevents a deleted-and-recreated
        // word from inheriting an in-flight result. Frequency edits keep the ID.
        Statement save(
            sql, "UPDATE entry SET codes=?,unsupported=? WHERE id=? AND codes IS NULL AND unsupported=0");
        auto updated = counts;
        for (auto& item : work) {
            save.bind(1, item.codes);
            save.bind(2, int64_t(item.codes.empty()));
            save.bind(3, item.id);
            save.run();
            if (!sqlite3_changes(sql)) {
                item.codes.clear();
                continue;
            }
            --updated.pending;
            if (item.codes.empty())
                ++updated.unsupported;
            else
                ++updated.encoded;
        }
        tx.commit();
        counts = updated;
        // Publish one committed batch per write lock. Recall never takes the DB lock.
        std::unique_lock write(memory->mutex);
        try {
            for (auto& item : work)
                if (!item.codes.empty())
                    memory->put_locked(item.pairs, std::move(item.codes));
        } catch (...) {
            // The database is authoritative. Rebind to recover a failed index update.
            memory->enabled = false;
            write.unlock();
            encoder.reset();
            memory.reset();
            resources.reset();
            rebuilding = false;
            throw;
        }
        write.unlock();
        activate_if_ready();
    }
}
} // namespace phono::engine
