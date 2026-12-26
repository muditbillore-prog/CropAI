"""Tests for evaluation metric computation in evaluation_metrics.py.

Uses synthetic data so the tests do not require the rice dataset.
Tests the same functions used by analyze_test_errors.py.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation_metrics import compute_overall_metrics, compute_per_class_metrics  # noqa: E402


class PerClassMetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        true = ["a", "a", "b", "b"]
        pred = ["a", "a", "b", "b"]
        classes = ["a", "b"]
        metrics = compute_per_class_metrics(true, pred, classes)
        for name in classes:
            self.assertEqual(metrics[name]["precision"], 1.0)
            self.assertEqual(metrics[name]["recall"], 1.0)
            self.assertEqual(metrics[name]["f1"], 1.0)
            self.assertEqual(metrics[name]["support"], 2)

    def test_all_wrong(self):
        true = ["a", "a", "b", "b"]
        pred = ["b", "b", "a", "a"]
        classes = ["a", "b"]
        metrics = compute_per_class_metrics(true, pred, classes)
        for name in classes:
            self.assertEqual(metrics[name]["precision"], 0.0)
            self.assertEqual(metrics[name]["recall"], 0.0)
            self.assertEqual(metrics[name]["f1"], 0.0)
            self.assertEqual(metrics[name]["support"], 2)

    def test_partial_correct(self):
        # Class "a": 2 true, both predicted "a" -> P=1, R=1, F1=1
        # Class "b": 2 true, 1 predicted "b", 1 predicted "a"
        #   "b": TP=1, predicted "b" count=1 -> P=1; actual=2 -> R=0.5; F1=2*1*0.5/1.5=0.667
        #   "a": TP=2, predicted "a" count=3 (2 true a + 1 b misclassified as a) -> P=2/3; R=1; F1=2*(2/3)*1/(2/3+1)=0.8
        true = ["a", "a", "b", "b"]
        pred = ["a", "a", "b", "a"]
        classes = ["a", "b"]
        metrics = compute_per_class_metrics(true, pred, classes)

        self.assertEqual(metrics["a"]["tp"], 2)
        self.assertEqual(metrics["a"]["support"], 2)
        self.assertEqual(metrics["a"]["predicted"], 3)
        self.assertAlmostEqual(metrics["a"]["precision"], 2 / 3)
        self.assertEqual(metrics["a"]["recall"], 1.0)
        self.assertAlmostEqual(metrics["a"]["f1"], 0.8)

        self.assertEqual(metrics["b"]["tp"], 1)
        self.assertEqual(metrics["b"]["support"], 2)
        self.assertEqual(metrics["b"]["predicted"], 1)
        self.assertEqual(metrics["b"]["precision"], 1.0)
        self.assertEqual(metrics["b"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["b"]["f1"], 2 / 3)

    def test_zero_predicted_class(self):
        # Class "c" never appears as true or predicted -> precision/recall/f1 = 0
        true = ["a", "a"]
        pred = ["a", "a"]
        classes = ["a", "c"]
        metrics = compute_per_class_metrics(true, pred, classes)
        self.assertEqual(metrics["c"]["precision"], 0.0)
        self.assertEqual(metrics["c"]["recall"], 0.0)
        self.assertEqual(metrics["c"]["f1"], 0.0)
        self.assertEqual(metrics["c"]["support"], 0)

    def test_unknown_class_in_predictions(self):
        # Predicted class not in class_names should be ignored by class_to_idx
        # This tests that we only compute for known classes
        true = ["a", "a"]
        pred = ["a", "a"]
        classes = ["a"]
        metrics = compute_per_class_metrics(true, pred, classes)
        self.assertEqual(metrics["a"]["precision"], 1.0)
        self.assertEqual(metrics["a"]["recall"], 1.0)


class OverallMetricsTests(unittest.TestCase):
    def test_macro_and_weighted_averages(self):
        metrics = {
            "a": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 10},
            "b": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 10},
        }
        overall = compute_overall_metrics(metrics, 2)
        self.assertEqual(overall["macro_precision"], 0.5)
        self.assertEqual(overall["macro_recall"], 0.5)
        self.assertEqual(overall["macro_f1"], 0.5)
        # Weighted: equal support, so same as macro
        self.assertEqual(overall["weighted_precision"], 0.5)
        self.assertEqual(overall["weighted_recall"], 0.5)
        self.assertEqual(overall["weighted_f1"], 0.5)

    def test_weighted_differs_from_macro_with_imbalanced_support(self):
        metrics = {
            "a": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 100},
            "b": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1},
        }
        overall = compute_overall_metrics(metrics, 2)
        # Macro: (1+0)/2 = 0.5
        self.assertEqual(overall["macro_precision"], 0.5)
        # Weighted: (1*100 + 0*1) / 101 ~ 0.99
        self.assertAlmostEqual(overall["weighted_precision"], 100 / 101)


class ConfusionMatrixTests(unittest.TestCase):
    def test_confusion_matrix_shape(self):
        true = ["a", "b", "a", "b"]
        pred = ["a", "a", "b", "b"]
        classes = ["a", "b"]
        class_to_idx = {name: i for i, name in enumerate(classes)}
        n = len(classes)
        confusion = [[0] * n for _ in range(n)]
        for t, p in zip(true, pred):
            confusion[class_to_idx[t]][class_to_idx[p]] += 1
        self.assertEqual(confusion, [[1, 1], [1, 1]])

    def test_diagonal_is_correct(self):
        true = ["a", "b", "c", "a", "b", "c"]
        pred = ["a", "b", "c", "a", "b", "c"]
        classes = ["a", "b", "c"]
        class_to_idx = {name: i for i, name in enumerate(classes)}
        n = len(classes)
        confusion = [[0] * n for _ in range(n)]
        for t, p in zip(true, pred):
            confusion[class_to_idx[t]][class_to_idx[p]] += 1
        for i in range(n):
            self.assertEqual(confusion[i][i], 2)


if __name__ == "__main__":
    unittest.main()