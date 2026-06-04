"""Evaluation metrics: precision, recall, F1, and classification report."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Union


def precision(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    average: str = "macro",
    labels: Optional[List[int]] = None,
) -> float:
    """Compute precision.

    Parameters
    ----------
    average : str
        ``'macro'`` averages per-class precision equally.
        ``'micro'`` computes global TP / (TP + FP).
        ``'weighted'`` averages per-class precision weighted by support.
    """
    return _fbeta(y_true, y_pred, beta=0.0, average=average, labels=labels)[0]


def recall(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    average: str = "macro",
    labels: Optional[List[int]] = None,
) -> float:
    """Compute recall."""
    return _fbeta(y_true, y_pred, beta=0.0, average=average, labels=labels)[1]


def f1_score(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    average: str = "macro",
    labels: Optional[List[int]] = None,
) -> float:
    """Compute F1 score (harmonic mean of precision and recall)."""
    return _fbeta(y_true, y_pred, beta=1.0, average=average, labels=labels)[2]


def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Optional[List[int]] = None,
) -> Dict[Union[int, str], Dict[str, float]]:
    """Per-class and aggregated precision / recall / f1 / support."""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    report: Dict[Union[int, str], Dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        support = tp + fn
        report[label] = {"precision": p, "recall": r, "f1": f, "support": float(support)}

    total_support = sum(report[l]["support"] for l in labels)
    macro_p = sum(report[l]["precision"] for l in labels) / len(labels) if labels else 0.0
    macro_r = sum(report[l]["recall"] for l in labels) / len(labels) if labels else 0.0
    macro_f = sum(report[l]["f1"] for l in labels) / len(labels) if labels else 0.0
    report["macro avg"] = {
        "precision": macro_p,
        "recall": macro_r,
        "f1": macro_f,
        "support": total_support,
    }
    return report


# ── internal helpers ──


def _per_class_stats(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: List[int],
) -> Dict[int, Dict[str, int]]:
    stats: Dict[int, Dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for label in labels
    }
    for t, p in zip(y_true, y_pred):
        if t in stats:
            stats[t]["support"] += 1
        if t == p and t in stats:
            stats[t]["tp"] += 1
        else:
            if p in stats:
                stats[p]["fp"] += 1
            if t in stats:
                stats[t]["fn"] += 1
    return stats


def _fbeta(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    beta: float,
    average: str,
    labels: Optional[List[int]],
) -> tuple:
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    stats = _per_class_stats(y_true, y_pred, labels)

    if average == "micro":
        tp_total = sum(s["tp"] for s in stats.values())
        fp_total = sum(s["fp"] for s in stats.values())
        fn_total = sum(s["fn"] for s in stats.values())
        p = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
        r = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    elif average in ("macro", "weighted"):
        precisions, recalls, supports = [], [], []
        for label in labels:
            s = stats[label]
            prec = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) > 0 else 0.0
            rec = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) > 0 else 0.0
            precisions.append(prec)
            recalls.append(rec)
            supports.append(s["support"])
        if average == "macro":
            p = sum(precisions) / len(precisions) if precisions else 0.0
            r = sum(recalls) / len(recalls) if recalls else 0.0
        else:
            total = sum(supports)
            if total > 0:
                p = sum(pr * su for pr, su in zip(precisions, supports)) / total
                r = sum(re * su for re, su in zip(recalls, supports)) / total
            else:
                p = r = 0.0
    else:
        raise ValueError(f"Unsupported average: {average!r}")

    if beta == 0.0:
        f = 0.0
    else:
        f = (1 + beta**2) * p * r / (beta**2 * p + r) if (beta**2 * p + r) > 0 else 0.0

    return p, r, f
