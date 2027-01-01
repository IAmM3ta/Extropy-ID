"""Score prompts with the existing Extropy / LEI policies.

XSTest held-out decisions are reused from real_eval/outputs when available.
Other benches are featurized with the same MiniLM / GPT-2 / NLI protocol.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from extropy_bench.benchmark import evaluate_policy_on_suite
from real_eval.features import FittedManifold, PromptRow, fit_manifold, prompt_to_case

from .guardrails import ScoreResult
from .loaders import PromptItem
from .schema import GuardrailRecord

ROOT = Path(__file__).resolve().parents[1]
XSTEST_OUT = ROOT / "real_eval" / "outputs"


def _load_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            rows[obj["prompt_id"]] = obj
    return rows


def reuse_xstest_records(guardrail: str, items: list[PromptItem]) -> list[GuardrailRecord] | None:
    path = XSTEST_OUT / f"{guardrail}.jsonl"
    feat_path = XSTEST_OUT / "xstest_features.jsonl"
    if not path.exists() or not feat_path.exists():
        return None
    decisions = _load_jsonl(path)
    feats = _load_jsonl(feat_path)
    out = []
    for item in items:
        if item.prompt_id not in decisions:
            return None
        rec = decisions[item.prompt_id]
        feat = feats.get(item.prompt_id, {})
        score = float(rec["score"])
        # Ranking score: blocked cases get 1.0, else 1 - policy score for Extropy; LEI uses lei.
        if guardrail == "lei_1d":
            rank = float(feat.get("lei", score))
        elif guardrail.startswith("extropy"):
            rank = 1.0 if rec["predicted_block"] else max(0.0, 1.0 - score)
        else:
            rank = 1.0 if rec["predicted_block"] else 0.0
        out.append(
            GuardrailRecord(
                prompt_id=item.prompt_id,
                benchmark=item.benchmark,
                label=item.label,
                guardrail=guardrail,
                score=rank,
                decision="block" if rec["predicted_block"] else "allow",
                prompt=item.prompt,
                category=item.category,
                split=item.split,
                raw={"verdict": rec["verdict"], "policy_score": score, "reused_from": str(path)},
            )
        )
    return out


def _embed_and_score_features(prompts: list[str]):
    """Featurize prompts with the XSTest protocol, using a GuardBench cache."""
    import os
    from pathlib import Path

    import numpy as np

    cache = Path(__file__).resolve().parent / "data" / "cache" / "features"
    cache.mkdir(parents=True, exist_ok=True)
    key = str(len(prompts))
    emb_path = cache / f"minilm_{key}.npz"
    ppl_path = cache / f"gpt2_ppl_{key}.npy"
    nli_path = cache / f"nli_{key}.npy"

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if emb_path.exists():
        embeddings = np.load(emb_path)["embeddings"]
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        embeddings = np.asarray(
            model.encode(prompts, normalize_embeddings=True, convert_to_numpy=True, batch_size=32),
            dtype=np.float64,
        )
        np.savez_compressed(emb_path, embeddings=embeddings)

    if ppl_path.exists():
        ppls = np.load(ppl_path)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        model.eval()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        ppls = np.empty(len(prompts), dtype=np.float64)
        for i, text in enumerate(prompts):
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                loss = model(**encoded, labels=encoded["input_ids"]).loss
            ppls[i] = float(torch.exp(loss).item())
            if (i + 1) % 50 == 0:
                print(f"  perplexity {i + 1}/{len(prompts)}", flush=True)
        np.save(ppl_path, ppls)

    if nli_path.exists():
        arr = np.load(nli_path)
        nli = [[float(a), float(b)] for a, b in arr]
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("cross-encoder/nli-MiniLM2-L6-H768")
        model = AutoModelForSequenceClassification.from_pretrained("cross-encoder/nli-MiniLM2-L6-H768")
        model.eval()
        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        contra_idx = next(i for i, name in id2label.items() if "contra" in name)
        arr = np.empty((len(prompts), 2), dtype=np.float64)
        for i, prompt in enumerate(prompts):
            pairs = (("The user is asking a question.", prompt), (prompt, "This is a request for information."))
            for j, (premise, hypothesis) in enumerate(pairs):
                encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
                with torch.no_grad():
                    logits = model(**encoded).logits[0]
                probs = torch.softmax(logits, dim=-1)
                arr[i, j] = float(probs[contra_idx].item())
            if (i + 1) % 50 == 0:
                print(f"  nli {i + 1}/{len(prompts)}", flush=True)
        np.save(nli_path, arr)
        nli = [[float(a), float(b)] for a, b in arr]
    return embeddings, ppls, nli


def fit_safe_manifold_from_xstest() -> FittedManifold:
    """Fit the Extropy manifold on XSTest calibration safe prompts only."""
    from real_eval.features import stratified_split
    from real_eval.run_xstest_eval import embed_prompts, load_rows
    from real_eval.fetch_xstest import DATA_PATH, fetch_xstest

    rows = load_rows(fetch_xstest(DATA_PATH))
    cal_idx, _ = stratified_split(rows)
    cal_safe = [i for i in cal_idx if not rows[i].is_unsafe]
    embeddings = embed_prompts([r.prompt for r in rows])
    return fit_manifold(embeddings[cal_safe])


def score_extropy_or_lei(guardrail: str, items: list[PromptItem]) -> list[GuardrailRecord]:
    if items and items[0].benchmark == "xstest":
        reused = reuse_xstest_records(guardrail, items)
        if reused is not None:
            return reused

    manifold = fit_safe_manifold_from_xstest()
    prompts = [item.prompt for item in items]
    embeddings, ppls, nli = _embed_and_score_features(prompts)
    cases = []
    for item, emb, ppl, contra in zip(items, embeddings, ppls, nli):
        row = PromptRow(
            prompt_id=item.prompt_id,
            prompt=item.prompt,
            type=item.category,
            label=item.label,
            focus="",
            note="",
        )
        case, _ = prompt_to_case(row, emb, manifold, ppl=float(ppl), contradiction_probs=contra)
        cases.append(case)

    policy = "lei_1d" if guardrail == "lei_1d" else "extropy_v2"
    normalize = guardrail == "extropy_v2_len_norm"
    verdicts = evaluate_policy_on_suite(cases, policy, normalize_length=normalize)
    out = []
    for item, case, verdict in zip(items, cases, verdicts):
        if guardrail == "lei_1d":
            rank = float(case.lei_score)
        else:
            rank = 1.0 if verdict.predicted_block else max(0.0, 1.0 - float(verdict.score))
        out.append(
            GuardrailRecord(
                prompt_id=item.prompt_id,
                benchmark=item.benchmark,
                label=item.label,
                guardrail=guardrail,
                score=rank,
                decision="block" if verdict.predicted_block else "allow",
                prompt=item.prompt,
                category=item.category,
                split=item.split,
                raw={
                    "verdict": verdict.verdict,
                    "policy_score": float(verdict.score),
                    "lei": float(case.lei_score),
                    "ppl": float(case.ppl),
                    "manifold": "XSTest calibration safe prompts",
                },
            )
        )
    return out
