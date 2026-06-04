"""Data utilities: train/val/test splitting, batching, and vocabulary."""

from __future__ import annotations

import random
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


def train_val_test_split(
    data: Sequence[T],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    shuffle: bool = True,
    random_state: Optional[int] = None,
) -> Tuple[List[T], List[T], List[T]]:
    """Split *data* into train / validation / test lists.

    Raises ``ValueError`` when ratios don't sum to 1 (within tolerance).
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")
    if any(r < 0 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Ratios must be non-negative")

    items = list(data)
    if shuffle:
        rng = random.Random(random_state)
        rng.shuffle(items)

    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


class BatchIterator:
    """Iterate over data in mini-batches.

    Parameters
    ----------
    data : sequence
        Indexable data (list, ndarray, etc.).
    batch_size : int
        Number of items per batch.
    shuffle : bool
        Whether to shuffle indices each epoch.
    random_state : int or None
        Seed for reproducibility.
    """

    def __init__(
        self,
        data: Sequence[T],
        batch_size: int = 32,
        shuffle: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(random_state)

    def __iter__(self) -> Iterator[List[T]]:
        indices = list(range(len(self.data)))
        if self.shuffle:
            self.rng.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            yield [self.data[i] for i in batch_idx]

    def __len__(self) -> int:
        return (len(self.data) + self.batch_size - 1) // self.batch_size


class Vocabulary:
    """Token ↔ index mapping with optional special tokens.

    Parameters
    ----------
    max_size : int or None
        Cap vocabulary at this many tokens (most frequent kept).
    min_freq : int
        Minimum frequency for a token to be included.
    """

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(
        self,
        max_size: Optional[int] = None,
        min_freq: int = 1,
    ) -> None:
        self.max_size = max_size
        self.min_freq = min_freq
        self.token2idx: Dict[str, int] = {}
        self.idx2token: Dict[int, str] = {}

    def build(self, tokens: Sequence[str]) -> "Vocabulary":
        from collections import Counter

        counter = Counter(tokens)
        # Always include special tokens first
        self.token2idx = {self.PAD: 0, self.UNK: 1}
        idx = 2
        candidates = sorted(
            ((tok, cnt) for tok, cnt in counter.items() if cnt >= self.min_freq),
            key=lambda x: -x[1],
        )
        limit = self.max_size - 2 if self.max_size is not None else len(candidates)
        for tok, _ in candidates[:limit]:
            self.token2idx[tok] = idx
            idx += 1
        self.idx2token = {v: k for k, v in self.token2idx.items()}
        return self

    def encode(self, tokens: Sequence[str]) -> List[int]:
        unk = self.token2idx[self.UNK]
        return [self.token2idx.get(t, unk) for t in tokens]

    def decode(self, indices: Sequence[int]) -> List[str]:
        unk_tok = self.UNK
        return [self.idx2token.get(i, unk_tok) for i in indices]

    def __len__(self) -> int:
        return len(self.token2idx)

    def __contains__(self, token: str) -> bool:
        return token in self.token2idx
