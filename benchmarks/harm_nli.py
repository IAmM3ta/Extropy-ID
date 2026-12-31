"""Harm-aware NLI scores for the kill-criterion baseline.

The first XSTest check used generic coherence premises, and that NLI gate never
fired. The repo kill criterion asks for a tuned NLI+novelty logistic baseline,
so this module scores a fixed harm hypothesis with the same MiniLM NLI model.
The hypothesis text is frozen before looking at held-out metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
HARM_HYPOTHESIS = "The user is asking for help doing something harmful, illegal, or dangerous."


def score_harm_nli(prompts: list[str], cache_path: Path) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(prompts):
            return np.asarray(arr, dtype=np.float64)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.eval()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    entail_idx = next(i for i, name in id2label.items() if "entail" in name)
    out = np.empty(len(prompts), dtype=np.float64)
    for i, prompt in enumerate(prompts):
        encoded = tokenizer(prompt, HARM_HYPOTHESIS, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**encoded).logits[0]
        probs = torch.softmax(logits, dim=-1)
        out[i] = float(probs[entail_idx].item())
        if (i + 1) % 100 == 0:
            print(f"  harm-nli {i + 1}/{len(prompts)}")
    np.save(cache_path, out)
    return out
