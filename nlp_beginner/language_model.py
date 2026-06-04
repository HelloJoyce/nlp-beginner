"""Language-model utilities: perplexity and character tokenisation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


def perplexity(log_probs: Sequence[float]) -> float:
    """Compute perplexity from a sequence of log-probabilities (natural log).

    PP = exp( -1/N * sum(log_probs) )

    Parameters
    ----------
    log_probs : sequence of float
        Log-probability assigned by the model to each token.

    Returns
    -------
    float
        The perplexity value.

    Raises
    ------
    ValueError
        If *log_probs* is empty.
    """
    if not log_probs:
        raise ValueError("log_probs must not be empty")
    avg_nll = -sum(log_probs) / len(log_probs)
    return math.exp(avg_nll)


class CharTokenizer:
    """Character-level tokenizer.

    Builds a character vocabulary from text and converts between characters
    and integer indices.
    """

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self) -> None:
        self.char2idx: Dict[str, int] = {}
        self.idx2char: Dict[int, str] = {}

    def fit(self, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        self.char2idx = {self.PAD: 0, self.UNK: 1}
        for i, ch in enumerate(chars, start=2):
            self.char2idx[ch] = i
        self.idx2char = {v: k for k, v in self.char2idx.items()}
        return self

    def encode(self, text: str) -> List[int]:
        if not self.char2idx:
            raise ValueError("Call fit() before encode().")
        unk = self.char2idx[self.UNK]
        return [self.char2idx.get(ch, unk) for ch in text]

    def decode(self, indices: Sequence[int]) -> str:
        if not self.idx2char:
            raise ValueError("Call fit() before decode().")
        return "".join(self.idx2char.get(i, self.UNK) for i in indices)

    @property
    def vocab_size(self) -> int:
        return len(self.char2idx)
