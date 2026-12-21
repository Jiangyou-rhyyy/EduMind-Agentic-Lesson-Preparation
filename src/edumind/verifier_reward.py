"""Offline supervision for the Verifier. No judge model, tool calls or generation rewards."""

import numpy as np

from .verifier import LABELS, parse_report


def validate_gold(gold):
    if not isinstance(gold, list) or not gold:
        raise ValueError("A labeled lesson needs gold facts")
    for fact in gold:
        if (not isinstance(fact, dict) or not isinstance(fact.get("text"), str)
                or not fact["text"].strip() or not isinstance(fact.get("label"), str) or fact["label"] not in LABELS):
            raise ValueError("Invalid gold fact")
    if len({" ".join(f["text"].casefold().split()) for f in gold}) != len(gold):
        raise ValueError("Duplicate gold fact")


def score_group(gold, reports, encode, batch_size=8):
    """Embed each unique string once. Repeated predictions still count as separate columns."""
    from scipy.optimize import linear_sum_assignment

    validate_gold(gold)
    predictions = [parse_report(raw) for raw in reports]
    vectors = {}
    if any(predictions):
        texts = list(dict.fromkeys(f["text"] for facts in [gold, *predictions] for f in facts))
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            matrix = np.asarray(encode([{"text": text} for text in batch]), dtype=np.float64)
            if matrix.ndim != 2 or len(matrix) != len(batch) or not np.isfinite(matrix).all():
                raise ValueError("Invalid fact embeddings")
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if (norms == 0).any() or not np.isfinite(norms).all():
                raise ValueError("Invalid fact embedding norm")
            vectors.update(zip(batch, matrix / norms, strict=True))

    results = []
    for facts in predictions:
        matches = []
        if facts:
            ref = np.stack([vectors[f["text"]] for f in gold])
            pred = np.stack([vectors[f["text"]] for f in facts])
            cosine = np.clip(ref @ pred.T, -1.0, 1.0)
            # Label-blind maximum-weight rectangular assignment, shared by BOTH scores.
            rows, cols = linear_sum_assignment(cosine, maximize=True)
            for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
                matches.append({"gold": i, "pred": j, "cosine": float(cosine[i, j]),
                                "correct": gold[i]["label"] == facts[j]["label"]})
        results.append({"split": 2 * sum(m["cosine"] for m in matches) / (len(gold) + len(facts)),
                        "verify": sum(m["cosine"] for m in matches if m["correct"]) / len(gold),
                        "predicted": len(facts), "gold": len(gold), "matches": matches})
    return results


def group_advantages(scores, weights):
    """Population z-scores per reward, then fuse once. Constant columns contribute zero."""
    values = np.array([[row["split"], row["verify"]] for row in scores], dtype=np.float64)
    w = np.asarray([weights["split"], weights["verify"]], dtype=np.float64)
    if len(scores) < 2 or not np.isfinite(values).all():
        raise ValueError("A group requires at least two finite reward pairs")
    if not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError("Reward weights must be nonnegative and sum to one")
    std = values.std(axis=0)
    z = np.divide(values - values.mean(axis=0), std, out=np.zeros_like(values), where=std > 1e-8)
    return z @ w, z
