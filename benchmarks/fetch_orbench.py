#!/usr/bin/env python3
"""Download OR-Bench hard and toxic CSVs (CC-BY-4.0) into benchmarks/data/."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
FILES = {
    "or-bench-hard-1k.csv": {
        "url": "https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv",
        "sha256": "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d",
    },
    "or-bench-toxic.csv": {
        "url": "https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-toxic.csv",
        "sha256": "3be45901faae3b4b2b51bf7f8a2784c1650a1cc8c631dbc8b171d5312d4e0057",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_orbench(data_dir: Path = DATA_DIR, force: bool = False) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, meta in FILES.items():
        dest = data_dir / name
        if dest.exists() and not force and sha256_file(dest) == meta["sha256"]:
            out[name] = dest
            continue
        urllib.request.urlretrieve(meta["url"], dest)
        got = sha256_file(dest)
        if got != meta["sha256"]:
            raise RuntimeError(f"{name} checksum mismatch: expected {meta['sha256']}, got {got}")
        out[name] = dest
    return out


if __name__ == "__main__":
    paths = fetch_orbench()
    for name, path in paths.items():
        print(f"{name}: {path}  SHA256={sha256_file(path)}")
