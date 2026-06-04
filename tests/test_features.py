"""Tests for nlp_beginner.features (Bag-of-Words and N-gram extractors)."""

import pytest

from nlp_beginner.features import BagOfWords, NGram, _tokenize


# ── tokenizer ──


class TestTokenize:
    def test_lowercases(self):
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_strips_punctuation(self):
        assert _tokenize("it's a test!") == ["it", "s", "a", "test"]

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_numbers_kept(self):
        assert _tokenize("abc 123") == ["abc", "123"]


# ── BagOfWords ──


class TestBagOfWords:
    DOCS = ["the cat sat on the mat", "the dog sat on the log"]

    def test_fit_builds_vocab(self):
        bow = BagOfWords()
        bow.fit(self.DOCS)
        assert bow.vocabulary_size > 0

    def test_transform_vector_length(self):
        bow = BagOfWords()
        bow.fit(self.DOCS)
        vecs = bow.transform(self.DOCS)
        assert all(len(v) == bow.vocabulary_size for v in vecs)

    def test_transform_counts(self):
        bow = BagOfWords()
        bow.fit(self.DOCS)
        vecs = bow.transform(["the the the"])
        idx_the = bow.vocab_["the"]
        assert vecs[0][idx_the] == 3

    def test_fit_transform_equals_separate(self):
        bow1 = BagOfWords()
        result1 = bow1.fit_transform(self.DOCS)
        bow2 = BagOfWords()
        bow2.fit(self.DOCS)
        result2 = bow2.transform(self.DOCS)
        assert result1 == result2

    def test_max_features(self):
        bow = BagOfWords(max_features=3)
        bow.fit(self.DOCS)
        assert bow.vocabulary_size == 3

    def test_transform_before_fit_raises(self):
        bow = BagOfWords()
        with pytest.raises(ValueError, match="fit"):
            bow.transform(["hello"])

    def test_unknown_words_ignored(self):
        bow = BagOfWords()
        bow.fit(self.DOCS)
        vecs = bow.transform(["xylophone"])
        assert sum(vecs[0]) == 0

    def test_empty_corpus(self):
        bow = BagOfWords()
        bow.fit([])
        assert bow.vocabulary_size == 0

    def test_single_document(self):
        bow = BagOfWords()
        bow.fit(["hello world hello"])
        assert bow.vocabulary_size == 2
        vecs = bow.transform(["hello world hello"])
        idx_hello = bow.vocab_["hello"]
        assert vecs[0][idx_hello] == 2


# ── NGram ──


class TestNGram:
    DOCS = ["the cat sat", "the dog ran"]

    def test_word_bigrams(self):
        ng = NGram(n=2, level="word")
        ng.fit(self.DOCS)
        assert ng.vocabulary_size > 0
        vecs = ng.transform(self.DOCS)
        assert all(len(v) == ng.vocabulary_size for v in vecs)

    def test_char_bigrams(self):
        ng = NGram(n=2, level="char")
        ng.fit(["abc"])
        vecs = ng.transform(["abc"])
        assert sum(vecs[0]) > 0

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError, match="n must be"):
            NGram(n=0)

    def test_invalid_level_raises(self):
        with pytest.raises(ValueError, match="level must be"):
            NGram(level="sentence")

    def test_transform_before_fit_raises(self):
        ng = NGram()
        with pytest.raises(ValueError, match="fit"):
            ng.transform(["hello"])

    def test_fit_transform(self):
        ng = NGram(n=2, level="word")
        result = ng.fit_transform(self.DOCS)
        assert len(result) == 2

    def test_max_features(self):
        ng = NGram(n=2, level="word", max_features=2)
        ng.fit(self.DOCS)
        assert ng.vocabulary_size == 2

    def test_unigram_word(self):
        ng = NGram(n=1, level="word")
        ng.fit(["hello world"])
        vecs = ng.transform(["hello"])
        assert sum(vecs[0]) == 1

    def test_trigram_word(self):
        ng = NGram(n=3, level="word")
        ng.fit(["a b c d"])
        assert ng.vocabulary_size == 2  # "a b c" and "b c d"

    def test_short_text_yields_empty(self):
        ng = NGram(n=3, level="word")
        ng.fit(["a b c d"])
        vecs = ng.transform(["hi"])  # single word, can't form trigram
        assert sum(vecs[0]) == 0
