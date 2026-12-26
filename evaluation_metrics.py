"""Shared evaluation metric computation for CropAI.

Provides pure functions for per-class precision, recall, F1-score, and
macro/weighted overall averages. Used by both analyze_test_errors.py and
tests/test_evaluation_metrics.py so the metric logic is implemented once and
tested once.

Functions take raw label lists and class names — they have no dependency on
YOLO, the dataset directory, or the dashboard, so they can be unit tested with
synthetic data.
"""
from collections import Counter


def compute_per_class_metrics(true_labels, pred_labels, class_names):
    """Compute per-class precision, recall, F1, and support.

    Args:
        true_labels: iterable of ground-truth class names.
        pred_labels: iterable of predicted class names.
        class_names: list of all known class names (sorted).

    Returns:
        dict mapping class_name -> {
            "precision": float,
            "recall": float,
            "f1": float,
            "support": int,
            "tp": int,
            "predicted": int,
        }
    """
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    n_classes = len(class_names)

    per_class = Counter(true_labels)
    per_class_correct = Counter()
    per_class_predicted = Counter(pred_labels)
    confusion = [[0] * n_classes for _ in range(n_classes)]

    for t, p in zip(true_labels, pred_labels):
        if t in class_to_idx and p in class_to_idx:
            confusion[class_to_idx[t]][class_to_idx[p]] += 1
            if t == p:
                per_class_correct[t] += 1

    metrics = {}
    for name in class_names:
        tp = per_class_correct[name]
        actual = per_class[name]          # TP + FN
        predicted = per_class_predicted[name]  # TP + FP
        precision = tp / predicted if predicted > 0 else 0.0
        recall = tp / actual if actual > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        metrics[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual,
            "tp": tp,
            "predicted": predicted,
        }
    return metrics


def compute_overall_metrics(metrics, n_classes):
    """Compute macro and weighted averages from per-class metrics.

    Args:
        metrics: dict from compute_per_class_metrics().
        n_classes: total number of classes.

    Returns:
        dict with macro_precision, macro_recall, macro_f1,
        weighted_precision, weighted_recall, weighted_f1.
    """
    macro_precision = sum(m["precision"] for m in metrics.values()) / n_classes
    macro_recall = sum(m["recall"] for m in metrics.values()) / n_classes
    macro_f1 = sum(m["f1"] for m in metrics.values()) / n_classes

    total_support = sum(m["support"] for m in metrics.values())
    weighted_precision = (
        sum(m["precision"] * m["support"] for m in metrics.values()) / total_support
        if total_support > 0 else 0.0
    )
    weighted_recall = (
        sum(m["recall"] * m["support"] for m in metrics.values()) / total_support
        if total_support > 0 else 0.0
    )
    weighted_f1 = (
        sum(m["f1"] * m["support"] for m in metrics.values()) / total_support
        if total_support > 0 else 0.0
    )

    return {
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
    }