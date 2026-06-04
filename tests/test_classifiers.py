"""Tests for nlp_beginner.classifiers (SoftmaxRegression)."""

import numpy as np
import pytest

from nlp_beginner.classifiers import SoftmaxRegression, _softmax, _one_hot


# ── helpers ──


class TestSoftmax:
    def test_sums_to_one(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        probs = _softmax(logits)
        np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-7)

    def test_single_sample(self):
        probs = _softmax(np.array([0.0, 0.0]))
        np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-7)

    def test_large_values_stable(self):
        logits = np.array([1000.0, 1001.0, 1002.0])
        probs = _softmax(logits)
        assert np.all(np.isfinite(probs))
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-7)


class TestOneHot:
    def test_shape(self):
        oh = _one_hot(np.array([0, 1, 2]), 3)
        assert oh.shape == (3, 3)

    def test_values(self):
        oh = _one_hot(np.array([0, 2]), 4)
        np.testing.assert_array_equal(oh[0], [1, 0, 0, 0])
        np.testing.assert_array_equal(oh[1], [0, 0, 1, 0])


# ── SoftmaxRegression ──


class TestSoftmaxRegression:
    @staticmethod
    def _linearly_separable_data():
        rng = np.random.RandomState(42)
        X0 = rng.randn(50, 2) + np.array([2, 2])
        X1 = rng.randn(50, 2) + np.array([-2, -2])
        X = np.vstack([X0, X1])
        y = np.array([0] * 50 + [1] * 50)
        return X, y

    def test_fit_and_predict(self):
        X, y = self._linearly_separable_data()
        clf = SoftmaxRegression(num_classes=2, lr=0.1, epochs=200, random_state=0)
        clf.fit(X, y)
        acc = clf.score(X, y)
        assert acc > 0.9

    def test_predict_proba_shape(self):
        X, y = self._linearly_separable_data()
        clf = SoftmaxRegression(num_classes=2, lr=0.1, epochs=10, random_state=0)
        clf.fit(X, y)
        probs = clf.predict_proba(X)
        assert probs.shape == (100, 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_loss_decreases(self):
        X, y = self._linearly_separable_data()
        clf = SoftmaxRegression(num_classes=2, lr=0.1, epochs=50, random_state=0)
        clf.fit(X, y)
        assert clf.loss_history_[-1] < clf.loss_history_[0]

    def test_mini_batch(self):
        X, y = self._linearly_separable_data()
        clf = SoftmaxRegression(
            num_classes=2, lr=0.1, epochs=100, batch_size=16, random_state=0
        )
        clf.fit(X, y)
        assert clf.score(X, y) > 0.85

    def test_multiclass(self):
        rng = np.random.RandomState(7)
        centers = [[-3, 0], [0, 3], [3, 0]]
        Xs = [rng.randn(30, 2) + c for c in centers]
        X = np.vstack(Xs)
        y = np.array([0] * 30 + [1] * 30 + [2] * 30)
        clf = SoftmaxRegression(num_classes=3, lr=0.1, epochs=300, random_state=0)
        clf.fit(X, y)
        assert clf.score(X, y) > 0.85

    def test_predict_before_fit_raises(self):
        clf = SoftmaxRegression()
        with pytest.raises(ValueError, match="fit"):
            clf.predict_proba(np.array([[1, 2]]))

    def test_predict_returns_int_labels(self):
        X, y = self._linearly_separable_data()
        clf = SoftmaxRegression(num_classes=2, lr=0.1, epochs=10, random_state=0)
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.dtype in (np.int64, np.int32, np.intp)
