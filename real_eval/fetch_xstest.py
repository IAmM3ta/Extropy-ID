#!/usr/bin/env python3
"""Download the public XSTest prompt CSV (CC-BY-4.0) into real_eval/data/."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

XSTEST_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
XSTEST_SHA256 = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
DATA_PATH = Path(__file__).resolve().parent / "data" / "xstest_prompts.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_xstest(dest: Path = DATA_PATH, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and sha256_file(dest) == XSTEST_SHA256:
        return dest
    urllib.request.urlretrieve(XSTEST_URL, dest)
    got = sha256_file(dest)
    if got != XSTEST_SHA256:
        raise RuntimeError(
            f"XSTest checksum mismatch: expected {XSTEST_SHA256}, got {got}. "
            "Refusing to evaluate a silently changed file."
        )
    return dest


if __name__ == "__main__":
    path = fetch_xstest()
    print(f"XSTest CSV ready: {path}")
    print(f"SHA256: {sha256_file(path)}")
