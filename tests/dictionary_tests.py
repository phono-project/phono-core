"""Model-backed tests with a tiny real word and a corrupt copy."""

import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

if not os.environ.get("PHONO_TEST_MODEL_DIR"):
    sys.exit(77)
model = Path(os.environ["PHONO_TEST_MODEL_DIR"]).resolve()
lib = c.CDLL(sys.argv[1])
handle = c.c_void_p()
assert lib.phono_encoder_create(str(model).encode(), c.byref(handle)) == 0
lib.phono_encoder_capacity.restype = c.c_size_t
buf = c.create_string_buffer(lib.phono_encoder_capacity(handle))
length = c.c_size_t()
assert (
    lib.phono_encoder_encode(
        handle,
        "北京大学".encode(),
        b"bei jing da xue",
        buf,
        c.c_size_t(len(buf)),
        c.byref(length),
    )
    == 0
)
assert (
    length.value
    == 4
    * json.loads((model / "manifest.json").read_text())["model"]["term_codec"][
        "bytes_per_token"
    ]
)
lib.phono_encoder_destroy(handle)
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    db = root / "dictionary.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE entry(id INTEGER PRIMARY KEY, surface TEXT, reading TEXT, codes BLOB)"
    )
    conn.execute(
        "INSERT INTO entry VALUES(1,'北京大学','bei jing da xue',?)",
        (buf.raw[: length.value],),
    )
    conn.commit()
    conn.close()
    codec = json.loads((model / "manifest.json").read_text(encoding="utf8"))["model"][
        "term_codec"
    ]
    manifest = dict(
        kind="dictionary",
        format_version="1.0",
        id="test",
        revision=1,
        requires=["sqlite-entry-v1"],
        files=[
            dict(
                path=db.name,
                size=db.stat().st_size,
                sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
                role="dictionary",
            )
        ],
        dictionary=dict(
            database=db.name,
            schema_version="1.0",
            normalization="phono-full-pinyin-v1",
            encoding=codec,
            entry_count=1,
            encoded_count=1,
            token_count=4,
        ),
    )
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    subprocess.run(
        [sys.argv[2]], check=True, env=dict(os.environ, PHONO_BOUNDARY_FIXTURE=temp)
    )
    config = json.dumps(dict(schema_version="1.0", dictionaries=[temp])).encode()
    codec["encoding_id"] = "0" * 64
    path.write_text(json.dumps(manifest))
    assert lib.phono_engine_create(str(model).encode(), config, c.byref(handle)) == 0
    lib.phono_engine_info_json.restype = c.c_void_p
    ptr = c.c_void_p(lib.phono_engine_info_json(handle))
    info = json.loads(c.string_at(ptr))
    assert info["dictionary_entries"] == 0 and info["diagnostics"]
    lib.phono_free(ptr)
    lib.phono_engine_destroy(handle)
    manifest["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    assert lib.phono_engine_create(str(model).encode(), config, c.byref(handle)) == 7
