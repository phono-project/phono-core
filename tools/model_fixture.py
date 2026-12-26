"""Install the digest-pinned model fixture for SDK CI. Python 3.14+."""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile


def prepare(url, digest, target):
    if not url.startswith("https://"):
        raise ValueError("expected HTTPS")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        root = Path(staging)
        archive = root / "model.zip"
        with urllib.request.urlopen(url, timeout=120) as src, archive.open("xb") as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                if dst.tell() + len(block) > 256 << 20:
                    raise ValueError("oversized fixture")
                dst.write(block)
        with archive.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError("fixture hash mismatch")
        with zipfile.ZipFile(archive) as z:
            # Only the exact signed-off fixture above can reach extraction.
            if (
                len(z.infolist()) > 128
                or sum(i.file_size for i in z.infolist()) > 512 << 20
            ):
                raise ValueError("fixture size")
            for info in z.infolist():
                if (
                    info.is_dir()
                    or any(p in ("", ".", "..") for p in info.filename.split("/"))
                    or any(c in info.filename for c in ":\\")
                ):
                    raise ValueError("bad fixture path")
                path = root / "package" / info.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        (root / "package").rename(target)


if __name__ == "__main__":
    prepare(
        os.environ["PHONO_MODEL_URL"],
        os.environ["PHONO_MODEL_SHA256"],
        Path("cache/models/rvq96"),
    )
