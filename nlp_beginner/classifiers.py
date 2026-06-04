"""Classifiers: Softmax (multinomial logistic) regression with NumPy."""

from __future__ import annotations

from typing import List, Optional

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    oh = np.zeros((labels.size, num_classes), dtype=np.float64)
    oh[np.arange(labels.size), labels] = 1.0
    return oh


class SoftmaxRegression:
    """Multinomial logistic (softmax) regression classifier.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    lr : float
        Learning rate for gradient descent.
    epochs : int
        Number of training epochs.
    batch_size : int or None
        Mini-batch size. ``None`` uses full-batch gradient descent.
    random_state : int or None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        num_classes: int = 2,
        lr: float = 0.01,
        epochs: int = 100,
        batch_size: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> None:
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.weights_: Optional[np.ndarray] = None
        self.bias_: Optional[np.ndarray] = None
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        self.weights_ = rng.randn(n_features, self.num_classes) * 0.01
        self.bias_ = np.zeros(self.num_classes)
        self.loss_history_ = []

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            bs = self.batch_size or n_samples
            for start in range(0, n_samples, bs):
                idx = indices[start : start + bs]
                X_batch = X[idx]
                y_batch = y[idx]
                probs = _softmax(X_batch @ self.weights_ + self.bias_)
                y_oh = _one_hot(y_batch, self.num_classes)
                grad_w = X_batch.T @ (probs - y_oh) / len(idx)
                grad_b = (probs - y_oh).mean(axis=0)
                self.weights_ -= self.lr * grad_w
                self.bias_ -= self.lr * grad_b

            probs_full = _softmax(X @ self.weights_ + self.bias_)
            loss = -np.log(probs_full[np.arange(n_samples), y] + 1e-12).mean()
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.bias_ is None:
            raise ValueError("Call fit() before predict_proba().")
        return _softmax(X @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))
