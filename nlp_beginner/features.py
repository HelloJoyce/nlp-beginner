"""Text feature extraction: Bag-of-Words and N-gram representations."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence


def _tokenize(text: str) -> List[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BagOfWords:
    """Bag-of-Words feature extractor.

    Builds a vocabulary from a corpus and converts documents to fixed-length
    frequency vectors.
    """

    def __init__(self, max_features: Optional[int] = None) -> None:
        self.max_features = max_features
        self.vocab_: Dict[str, int] = {}

    def fit(self, documents: Sequence[str]) -> "BagOfWords":
        counter: Counter[str] = Counter()
        for doc in documents:
            counter.update(set(_tokenize(doc)))
        most_common = counter.most_common(self.max_features)
        self.vocab_ = {word: idx for idx, (word, _) in enumerate(most_common)}
        return self

    def transform(self, documents: Sequence[str]) -> List[List[int]]:
        if not self.vocab_:
            raise ValueError("Call fit() before transform().")
        vectors: List[List[int]] = []
        for doc in documents:
            vec = [0] * len(self.vocab_)
            for token in _tokenize(doc):
                if token in self.vocab_:
                    vec[self.vocab_[token]] += 1
            vectors.append(vec)
        return vectors

    def fit_transform(self, documents: Sequence[str]) -> List[List[int]]:
        return self.fit(documents).transform(documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vocab_)


class NGram:
    """N-gram feature extractor.

    Extracts character or word n-grams from text and builds frequency vectors.
    """

    def __init__(
        self,
        n: int = 2,
        level: str = "word",
        max_features: Optional[int] = None,
    ) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        if level not in ("word", "char"):
            raise ValueError("level must be 'word' or 'char'")
        self.n = n
        self.level = level
        self.max_features = max_features
        self.vocab_: Dict[str, int] = {}

    def _extract_ngrams(self, text: str) -> List[str]:
        if self.level == "word":
            tokens = _tokenize(text)
        else:
            tokens = list(text.lower())
        return [
            " ".join(tokens[i : i + self.n])
            for i in range(len(tokens) - self.n + 1)
        ]

    def fit(self, documents: Sequence[str]) -> "NGram":
        counter: Counter[str] = Counter()
        for doc in documents:
            counter.update(self._extract_ngrams(doc))
        most_common = counter.most_common(self.max_features)
        self.vocab_ = {ng: idx for idx, (ng, _) in enumerate(most_common)}
        return self

    def transform(self, documents: Sequence[str]) -> List[List[int]]:
        if not self.vocab_:
            raise ValueError("Call fit() before transform().")
        vectors: List[List[int]] = []
        for doc in documents:
            vec = [0] * len(self.vocab_)
            for ng in self._extract_ngrams(doc):
                if ng in self.vocab_:
                    vec[self.vocab_[ng]] += 1
            vectors.append(vec)
        return vectors

    def fit_transform(self, documents: Sequence[str]) -> List[List[int]]:
        return self.fit(documents).transform(documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vocab_)
