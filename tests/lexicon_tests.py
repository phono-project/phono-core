"""Writable lexicon and dynamic recall through the installed C interface."""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event

api = c.CDLL(sys.argv[1])
ptr = c.c_void_p
api.phono_last_error_message.restype = c.c_char_p
api.phono_context_manager_get_by_id.restype = ptr
config = b'{"schema_version":"1.0"}'
SET, ADD, REMOVE = range(3)
INVALID, CANCELLED, STORAGE, BUSY = 1, 6, 9, 10
university = ("北京大学".encode(), b"bei jing da xue")
campus = ("大学".encode(), b"da xue")
city = ("北京".encode(), b"bei jing")
unsupported = ("北京".encode(), b"b j")


class Change(c.Structure):
    _fields_ = [("word", c.c_char_p), ("reading", c.c_char_p),
                ("op", c.c_int), ("frequency", c.c_int64)]


class Progress(c.Structure):
    _fields_ = [(key, c.c_int64) for key in ("total", "encoded", "unsupported", "pending")]


class Beam(c.Structure):
    _fields_ = [("score", c.c_double), ("ids", ptr), ("count", c.c_int32), ("text", c.c_char_p)]


class Result(c.Structure):
    _fields_ = [("status", c.c_int), ("beams", c.POINTER(Beam)), ("count", c.c_int32),
                ("seq", c.c_int32), ("history", c.c_int32)]


progress_fn = c.CFUNCTYPE(None, c.POINTER(Progress), ptr)
cancel_fn = c.CFUNCTYPE(c.c_int, ptr)


def ok(status):
    assert status == 0, (status, api.phono_last_error_message())


def create(stack, kind, *args):
    handle = ptr()
    verb = "open" if kind == "lexicon" else "create"
    ok(getattr(api, f"phono_{kind}_{verb}")(*args, c.byref(handle)))
    stack.callback(getattr(api, f"phono_{kind}_destroy"), handle)
    return handle


def read(db, op="info", *args):
    result = ptr()
    ok(getattr(api, f"phono_lexicon_{op}_json")(db, *args, c.byref(result)))
    try:
        return json.loads(c.string_at(result))
    finally:
        api.phono_free(result)


def apply(db, *rows):
    changes = (Change * len(rows))(*(Change(*key, op, freq) for key, op, freq in rows))
    return api.phono_lexicon_apply(db, changes, c.c_size_t(len(rows)))


def score(session, context):
    ids = (c.c_int32 * 4)(*token_ids)
    result = Result()
    ok(api.phono_session_generate(session, context, ids, 4, None, 0, None, None, c.byref(result)))
    try:
        assert result.count
        return result.beams[0].score
    finally:
        api.phono_generate_result_free(c.byref(result))


def alternate_model(model, dst):
    # Permute the first joint RVQ stage. This changes real codes and identity
    # without changing their width, tensor shapes or the model revision.
    shutil.copytree(model, dst)
    manifest = dst / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    codec = meta["model"]["term_codec"]
    files = {row["path"]: row for row in meta["files"]}
    joint = "bins/rvq/joint.f32le"
    buf = (dst / joint).read_bytes()
    row = codec["width"] * 2 * 4
    end = codec["joint"][0] * row
    buf = buf[row:end] + buf[:row] + buf[end:]
    (dst / joint).write_bytes(buf)
    files[joint]["sha256"] = hashlib.sha256(buf).hexdigest()
    del codec["encoding_id"]
    bound = ["bins/term_encoder.pte", "bins/embeddings/text.f32le", "bins/embeddings/pinyin.f32le",
             joint, "bins/rvq/v_refine.f32le", "vocabs/context_vocab.txt", "vocabs/pinyin_vocab.txt"]
    identity = ["phono-full-pinyin-v1", json.dumps(codec, sort_keys=True, separators=(",", ":"),
                                                 ensure_ascii=False), *(files[p]["sha256"] for p in bound)]
    codec["encoding_id"] = hashlib.sha256("\n".join(identity).encode()).hexdigest()
    manifest.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return str(dst).encode()


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    path = str(root / "用户.sqlite3").encode()
    with ExitStack() as stack:
        db = create(stack, "lexicon", path)
        duplicate = ptr()
        assert api.phono_lexicon_open(path, c.byref(duplicate)) == STORAGE and not duplicate
        assert apply(db, (city, SET, 3), ((b"x", b"bad  reading"), SET, 1)) == INVALID
        assert read(db)["total"] == 0
        ok(apply(db, (university, SET, 7), (university, ADD, 2), (city, SET, 1),
                 (unsupported, SET, 3)))
        first = read(db, "list", c.c_int64(0), 1)[0]
        assert first["frequency"] == 9 and first["state"] == "pending"
        assert len(read(db, "list", c.c_int64(first["id"]), 5)) == 2
        assert api.phono_lexicon_encode_pending(db, 1, None, None, None) == INVALID
    if not os.environ.get("PHONO_TEST_MODEL_DIR"):
        sys.exit(0)
    model = Path(os.environ["PHONO_TEST_MODEL_DIR"]).resolve()
    with ExitStack() as stack:
        engine = create(stack, "engine", str(model).encode(), config)
        token_ids = [api.phono_tokenizer_find_pinyin_id_exact(engine, part)
                     for part in university[1].split()]
        session = create(stack, "session", engine, config)
        manager = create(stack, "context_manager", engine, config, 1)
        context = ptr(api.phono_context_manager_get_by_id(manager, 0))
        baseline = score(session, context)
        with ExitStack() as store:
            db = create(store, "lexicon", path)
            ok(api.phono_lexicon_bind_model(db, engine))
            ok(api.phono_session_set_lexicon(session, db))
            assert not read(db)["ready"]
            updates = []

            @progress_fn
            def report(p, _):
                updates.append((p.contents.encoded, p.contents.pending))

            stop = cancel_fn(lambda _: int(updates[-1][0] == 1))
            assert api.phono_lexicon_encode_pending(db, 1, report, stop, None) == CANCELLED
            assert updates == [(0, 3), (1, 2)] and not read(db)["running"]
            assert score(session, context) == baseline  # no partially migrated index
            old_id = read(db, "lookup", *city)["id"]

        with ExitStack() as store:
            db = create(store, "lexicon", path)
            ok(api.phono_lexicon_bind_model(db, engine))
            ok(api.phono_session_set_lexicon(session, db))
            assert read(db)["encoded"] == 1
            started, resume = Event(), Event()
            events = []

            @progress_fn
            def pause(p, _):
                events.append(p.contents.pending)
                if not started.is_set():
                    started.set()
                    resume.wait(10)

            with ThreadPoolExecutor(1) as pool:
                job = pool.submit(api.phono_lexicon_encode_pending, db, 2, pause, None, None)
                try:
                    assert started.wait(5)
                    assert api.phono_lexicon_bind_model(db, engine) == BUSY
                    assert api.phono_lexicon_encode_pending(db, 2, None, None, None) == BUSY
                    ok(apply(db, (city, REMOVE, 0), (city, SET, 8), (campus, SET, 2),
                             (university, ADD, 1)))
                    assert score(session, context) == baseline
                finally:
                    resume.set()
                ok(job.result())
            assert events == [2, 2, 0]  # stale city result skipped, both new ids processed
            assert read(db)["ready"] and read(db)["unsupported"] == 1
            assert read(db, "lookup", *city)["id"] > old_id
            record = read(db, "lookup", *university)
            assert record["frequency"] == 10
            ok(apply(db, (city, REMOVE, 0), (campus, REMOVE, 0)))
            with_user = score(session, context)
            assert abs(with_user - baseline) > 1e-6
            ok(api.phono_lexicon_bind_model(db, engine))
            assert score(session, context) == with_user
            assert apply(db, (university, REMOVE, 0), (city, SET, 0)) == INVALID
            assert read(db, "lookup", *university) == record
            assert score(session, context) == with_user
            ok(apply(db, (university, REMOVE, 0)))
            assert read(db, "lookup", *university) is None
            assert score(session, context) == baseline
            # Delete after ET has encoded the word but before the batch commits.
            ok(apply(db, (university, SET, 10)))
            polls = []

            @cancel_fn
            def remove_at_commit(_):
                polls.append(None)
                if len(polls) == 2:
                    polls.append(apply(db, (university, REMOVE, 0)))
                return 0

            ok(api.phono_lexicon_encode_pending(db, 1, None, remove_at_commit, None))
            assert polls == [None, None, 0]
            assert read(db, "lookup", *university) is None
            assert read(db)["encoded"] == 0 and score(session, context) == baseline
            ok(apply(db, (university, SET, 10)))
            ok(api.phono_lexicon_encode_pending(db, 4, None, None, None))
            assert score(session, context) == with_user

            alt = create(stack, "engine", alternate_model(model, root / "alternate"), config)
            ok(api.phono_lexicon_bind_model(db, alt))
            assert score(session, context) == baseline
            assert api.phono_session_set_lexicon(session, db) == INVALID
            assert read(db)["pending"] == 2 and read(db)["unsupported"] == 0
            assert api.phono_lexicon_encode_pending(db, 1, None, cancel_fn(lambda _: 1), None) == CANCELLED
            assert not read(db)["ready"] and read(db)["pending"] == 2
            ok(api.phono_lexicon_encode_pending(db, 1, None, None, None))
            migrated = read(db, "lookup", *university)
            assert migrated["encoding_id"] != record["encoding_id"]
            assert migrated["codes"] != record["codes"] and migrated["frequency"] == 10
            ok(api.phono_lexicon_bind_model(db, engine))
            ok(api.phono_lexicon_encode_pending(db, 1, None, None, None))
            assert read(db, "lookup", *university)["codes"] == record["codes"]
            ok(api.phono_session_set_lexicon(session, db))
        assert score(session, context) == with_user
        ok(api.phono_session_set_lexicon(session, None))
        assert score(session, context) == baseline

        with ExitStack() as owner:
            index = create(owner, "dynamic_dict", engine)
            ok(api.phono_session_set_dynamic_dict(session, index))
            codes = bytes(record["codes"])
            args = (*university, codes, c.c_size_t(len(codes)))
            identity = record["encoding_id"].encode()
            assert api.phono_dynamic_dict_upsert(index, b"other", *args) == INVALID
            for clear in (False, True, None):
                ok(api.phono_dynamic_dict_upsert(index, identity, *args))
                assert score(session, context) == with_user
                if clear is None:
                    break
                if clear:
                    ok(api.phono_dynamic_dict_clear(index))
                else:
                    ok(api.phono_dynamic_dict_remove(index, *university))
                assert score(session, context) == baseline
        assert score(session, context) == with_user

        with ExitStack() as store:
            db = create(store, "lexicon", b":memory:")
            with ExitStack() as transient:
                tmp = create(transient, "engine", str(model).encode(), config)
                ok(api.phono_lexicon_bind_model(db, tmp))
            edits = []

            @progress_fn
            def append_at_idle(p, _):
                if not p.contents.pending and not edits:
                    edits.append(apply(db, (city, SET, 1)))

            ok(api.phono_lexicon_encode_pending(db, 1, append_at_idle, None, None))
            assert edits == [0] and read(db)["encoded"] == 1 and not read(db)["running"]
