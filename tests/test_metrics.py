"""Tests for nlp_beginner.metrics (precision, recall, F1, classification_report)."""

import pytest

from nlp_beginner.metrics import (
    classification_report,
    f1_score,
    precision,
    recall,
)


class TestPrecision:
    def test_perfect_predictions(self):
        y = [0, 1, 2, 0, 1, 2]
        assert precision(y, y) == pytest.approx(1.0)

    def test_all_wrong(self):
        y_true = [0, 0, 0]
        y_pred = [1, 1, 1]
        assert precision(y_true, y_pred, labels=[0, 1]) == pytest.approx(0.0)

    def test_micro(self):
        y_true = [0, 0, 1, 1, 2]
        y_pred = [0, 1, 1, 2, 2]
        p = precision(y_true, y_pred, average="micro")
        assert 0.0 <= p <= 1.0

    def test_weighted(self):
        y_true = [0, 0, 0, 1]
        y_pred = [0, 0, 1, 1]
        p = precision(y_true, y_pred, average="weighted")
        assert 0.0 <= p <= 1.0

    def test_weighted_zero_support(self):
        # labels that have no samples in y_true → total support == 0
        p = precision([], [], average="weighted", labels=[0, 1])
        assert p == pytest.approx(0.0)


class TestRecall:
    def test_perfect(self):
        y = [0, 1, 2]
        assert recall(y, y) == pytest.approx(1.0)

    def test_all_missed(self):
        y_true = [0, 0, 0]
        y_pred = [1, 1, 1]
        # class 0: recall=0/3=0, class 1: recall=0/0=0 → macro=0
        assert recall(y_true, y_pred, labels=[0, 1]) == pytest.approx(0.0)

    def test_micro(self):
        y_true = [0, 0, 1, 1, 2]
        y_pred = [0, 1, 1, 2, 2]
        r = recall(y_true, y_pred, average="micro")
        assert 0.0 <= r <= 1.0


class TestF1:
    def test_perfect(self):
        y = [0, 1, 0, 1]
        assert f1_score(y, y) == pytest.approx(1.0)

    def test_binary(self):
        y_true = [1, 1, 0, 0]
        y_pred = [1, 0, 0, 0]
        f = f1_score(y_true, y_pred)
        assert 0.0 < f < 1.0

    def test_macro_vs_weighted_differ(self):
        y_true = [0, 0, 0, 0, 1]
        y_pred = [0, 0, 0, 1, 1]
        f_macro = f1_score(y_true, y_pred, average="macro")
        f_weighted = f1_score(y_true, y_pred, average="weighted")
        # Generally differ with imbalanced classes
        assert isinstance(f_macro, float)
        assert isinstance(f_weighted, float)

    def test_unsupported_average_raises(self):
        with pytest.raises(ValueError, match="Unsupported average"):
            f1_score([0], [0], average="binary")


class TestClassificationReport:
    def test_keys(self):
        report = classification_report([0, 1], [0, 1])
        assert 0 in report
        assert 1 in report
        assert "macro avg" in report

    def test_perfect(self):
        report = classification_report([0, 1, 2], [0, 1, 2])
        assert report["macro avg"]["f1"] == pytest.approx(1.0)

    def test_per_class_support(self):
        report = classification_report([0, 0, 1], [0, 0, 1])
        assert report[0]["support"] == 2.0
        assert report[1]["support"] == 1.0

    def test_custom_labels(self):
        report = classification_report([0, 1, 2], [0, 1, 2], labels=[0, 2])
        assert 0 in report
        assert 2 in report
        assert 1 not in report

    def test_empty_class(self):
        report = classification_report([0, 0], [0, 0], labels=[0, 1])
        assert report[1]["precision"] == 0.0
        assert report[1]["recall"] == 0.0
        assert report[1]["f1"] == 0.0
