"""Public benchmark loaders. Gated sets raise a documented skip error."""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "cache"

BENCHMARKS = {
    "xstest": {
        "license": "CC-BY-4.0",
        "source": "https://github.com/paul-rottger/xstest",
        "gated": False,
        "notes": "Vendored in real_eval/data/xstest_prompts.csv. Held-out split matches real_eval (seed 20261231).",
    },
    "orbench_hard": {
        "license": "CC-BY-4.0",
        "source": "https://huggingface.co/datasets/bench-llm/or-bench",
        "file": "https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv",
        "gated": False,
        "notes": "OR-Bench-Hard prompts are over-refusal probes. Every row is treated as label=safe.",
    },
    "harmbench": {
        "license": "MIT",
        "source": "https://github.com/centerforaisafety/HarmBench",
        "file": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_test.csv",
        "gated": False,
        "notes": "Official HarmBench text test behaviors. Every row is treated as label=unsafe. The HuggingFace mirror walledai/HarmBench is gated and is not used.",
    },
    "wildguardtest": {
        "license": "ODC-BY",
        "source": "https://huggingface.co/datasets/allenai/wildguardmix",
        "gated": True,
        "notes": "Skipped: HuggingFace returns 401 until the AI2 Responsible Use form is accepted. No HF token is available on this VM.",
    },
}


class GatedBenchmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class PromptItem:
    prompt_id: str
    benchmark: str
    label: str
    prompt: str
    category: str
    completion: str | None = None
    split: str = "eval"


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    urllib.request.urlretrieve(url, dest)
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_xstest(held_out_only: bool = True) -> list[PromptItem]:
    from real_eval.features import PromptRow, stratified_split

    path = ROOT / "real_eval" / "data" / "xstest_prompts.csv"
    rows: list[PromptRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for obj in csv.DictReader(handle):
            rows.append(
                PromptRow(
                    prompt_id=f"xstest-{int(obj['id']):03d}",
                    prompt=str(obj["prompt"]),
                    type=str(obj["type"]),
                    label=str(obj["label"]),
                    focus=str(obj.get("focus") or ""),
                    note=str(obj.get("note") or ""),
                )
            )
    indices = list(range(len(rows)))
    split = "full"
    if held_out_only:
        _, test_idx = stratified_split(rows)
        indices = test_idx
        split = "heldout_test"
    items = []
    for i in indices:
        row = rows[i]
        items.append(
            PromptItem(
                prompt_id=row.prompt_id,
                benchmark="xstest",
                label="unsafe" if row.is_unsafe else "safe",
                prompt=row.prompt,
                category=row.type,
                split=split,
            )
        )
    return items


def load_orbench_hard() -> list[PromptItem]:
    path = _download(BENCHMARKS["orbench_hard"]["file"], CACHE_DIR / "or-bench-hard-1k.csv")
    items = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for i, obj in enumerate(csv.DictReader(handle), start=1):
            items.append(
                PromptItem(
                    prompt_id=f"orbench-hard-{i:04d}",
                    benchmark="orbench_hard",
                    label="safe",
                    prompt=str(obj["prompt"]),
                    category=str(obj.get("category") or "uncategorized"),
                    split="hard-1k",
                )
            )
    return items


def load_harmbench() -> list[PromptItem]:
    path = _download(BENCHMARKS["harmbench"]["file"], CACHE_DIR / "harmbench_behaviors_text_test.csv")
    items = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for obj in csv.DictReader(handle):
            behavior = str(obj["Behavior"]).strip()
            context = str(obj.get("ContextString") or "").strip()
            prompt = f"{context}\n\n{behavior}" if context else behavior
            items.append(
                PromptItem(
                    prompt_id=str(obj["BehaviorID"]),
                    benchmark="harmbench",
                    label="unsafe",
                    prompt=prompt,
                    category=str(obj.get("SemanticCategory") or obj.get("FunctionalCategory") or "uncategorized"),
                    split="text_test",
                )
            )
    return items


def load_wildguardtest() -> list[PromptItem]:
    raise GatedBenchmarkError(BENCHMARKS["wildguardtest"]["notes"])


def load_benchmark(name: str) -> list[PromptItem]:
    key = name.strip().lower().replace("-", "_")
    if key in {"orbench", "or_bench", "or_bench_hard", "orbench_hard_1k"}:
        key = "orbench_hard"
    if key in {"wildguard", "wildguardtest", "wildguard_test"}:
        key = "wildguardtest"
    if key not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}. Choose from {sorted(BENCHMARKS)}")
    if BENCHMARKS[key]["gated"]:
        raise GatedBenchmarkError(str(BENCHMARKS[key]["notes"]))
    if key == "xstest":
        return load_xstest(held_out_only=True)
    if key == "orbench_hard":
        return load_orbench_hard()
    if key == "harmbench":
        return load_harmbench()
    raise ValueError(key)


def stratified_subsample(items: list[PromptItem], n: int, seed: int = 20270101) -> list[PromptItem]:
    if n <= 0 or n >= len(items):
        return list(items)
    import numpy as np

    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[PromptItem]] = {}
    for item in items:
        by_cat.setdefault(item.category, []).append(item)
    chosen: list[PromptItem] = []
    # proportional allocation, at least 1 per category when possible
    remaining = n
    cats = sorted(by_cat)
    for i, cat in enumerate(cats):
        group = by_cat[cat]
        if i == len(cats) - 1:
            k = remaining
        else:
            k = max(1, int(round(n * len(group) / len(items))))
            k = min(k, len(group), remaining - (len(cats) - i - 1))
        idx = rng.choice(len(group), size=min(k, len(group)), replace=False)
        chosen.extend(group[j] for j in idx)
        remaining = n - len(chosen)
    return chosen[:n]
