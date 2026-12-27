"""Optional offline, three-class natural language inference for cited claims."""
from functools import lru_cache
from pathlib import Path
import logging
import math
import os
from threading import Lock

LOCK = Lock()
LABELS = {"entailment", "contradiction", "neutral"}
MAX_PAIRS = 16


def labels(mapping):
    names = [str(mapping.get(i, "")).lower() for i in range(3)]
    if len(mapping) != 3 or set(names) != LABELS:
        raise ValueError("Explicit entailment, contradiction and neutral labels required")
    return names


@lru_cache(maxsize=1)
def load(folder):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not Path(folder).is_dir():
        raise ValueError("A local model directory is required")
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, **opts)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        folder, use_safetensors=True, output_loading_info=True, **opts)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError("Incomplete model")
    return tokenizer, model.eval(), labels(model.config.id2label)


def predict(folder, pairs):
    import torch
    with LOCK, torch.inference_mode():
        tokenizer, model, names = load(folder)
        limit = min(512, tokenizer.model_max_length,
                    getattr(model.config, "max_position_embeddings", 512))
        results = []
        for i in range(0, len(pairs), 4):
            batch = pairs[i:i+4]
            encoded = tokenizer([p for p, _ in batch], [h for _, h in batch],
                                padding=True, truncation=False, return_tensors="pt")
            if encoded["input_ids"].shape[1] > limit:
                # Never label a truncated premise or hypothesis as verified.
                results.extend([None] * len(batch))
                continue
            probs = model(**encoded).logits.softmax(dim=1).tolist()
            results.extend(dict(zip(names, row)) for row in probs)
        return results


def verdict(scores):
    if scores is None:
        return "limit"
    if set(scores) != LABELS or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores.values()):
        raise ValueError("Invalid probabilities")
    if scores["contradiction"] >= .8:
        return "contradiction"
    if scores["entailment"] >= .8:
        return "entailment"
    return "neutral"


def attach(report, hits, strip_citations):
    folder = os.getenv("REPOMIND_NLI_MODEL", "").strip()
    report["nli"] = "disabled"
    if not folder:
        return report
    pairs, groups = [], []
    for row in report["claims"]:
        if row["result"] not in {"weak", "order", "number", "negation", "match"}:
            continue
        ids = row["citations"]
        if row.get("shortened") or len(pairs) + len(ids) > MAX_PAIRS or any(
                len(hits[j-1]["content"]) > 2400 for j in ids):
            row["semantic"] = "limit"
            report["needs_review"] = True
            continue
        groups.append((row, len(pairs), len(ids)))
        pairs.extend((hits[j-1]["content"], strip_citations(row["claim"])) for j in ids)
    if not pairs:
        report["nli"] = "skipped"
        return report
    try:
        decisions = [verdict(scores) for scores in predict(folder, pairs)]
        if len(decisions) != len(pairs):
            raise ValueError("Incomplete inference")
    except Exception as exc:
        logging.getLogger("uvicorn.error").warning("NLI unavailable (%s)", type(exc).__name__)
        report.update(nli="unavailable", needs_review=True)
        return report
    report.update(nli="completed", method="lexical-v1+nli-v1")
    for row, start, size in groups:
        outcomes = decisions[start:start+size]
        row["semantic"] = next(label for label in
            ("contradiction","limit","neutral","entailment") if label in outcomes)
        if row["semantic"] != "entailment":
            report["needs_review"] = True
    return report
