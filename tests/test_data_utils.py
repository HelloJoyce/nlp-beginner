"""Tests for nlp_beginner.data_utils (splitting, batching, vocabulary)."""

import pytest

from nlp_beginner.data_utils import BatchIterator, Vocabulary, train_val_test_split


# ── train_val_test_split ──


class TestTrainValTestSplit:
    DATA = list(range(100))

    def test_default_ratios(self):
        train, val, test = train_val_test_split(self.DATA, random_state=0)
        assert len(train) == 80
        assert len(val) == 10
        assert len(test) == 10

    def test_all_items_preserved(self):
        train, val, test = train_val_test_split(self.DATA, random_state=0)
        assert sorted(train + val + test) == self.DATA

    def test_no_shuffle(self):
        train, val, test = train_val_test_split(
            self.DATA, shuffle=False, random_state=0
        )
        assert train == list(range(80))

    def test_custom_ratios(self):
        train, val, test = train_val_test_split(
            self.DATA,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            random_state=0,
        )
        assert len(train) == 60
        assert len(val) == 20

    def test_bad_ratios_raise(self):
        with pytest.raises(ValueError, match="sum to 1"):
            train_val_test_split(self.DATA, train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)

    def test_negative_ratio_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            train_val_test_split(self.DATA, train_ratio=-0.1, val_ratio=0.6, test_ratio=0.5)

    def test_empty_data(self):
        train, val, test = train_val_test_split([])
        assert train == val == test == []

    def test_reproducibility(self):
        a = train_val_test_split(self.DATA, random_state=42)
        b = train_val_test_split(self.DATA, random_state=42)
        assert a == b


# ── BatchIterator ──


class TestBatchIterator:
    def test_correct_num_batches(self):
        data = list(range(10))
        it = BatchIterator(data, batch_size=3, shuffle=False)
        batches = list(it)
        assert len(batches) == 4  # ceil(10/3)

    def test_all_items_covered(self):
        data = list(range(10))
        it = BatchIterator(data, batch_size=3, shuffle=False)
        items = [x for batch in it for x in batch]
        assert sorted(items) == data

    def test_batch_size_one(self):
        data = [1, 2, 3]
        it = BatchIterator(data, batch_size=1, shuffle=False)
        batches = list(it)
        assert batches == [[1], [2], [3]]

    def test_batch_size_larger_than_data(self):
        data = [1, 2]
        it = BatchIterator(data, batch_size=100, shuffle=False)
        batches = list(it)
        assert len(batches) == 1

    def test_len(self):
        it = BatchIterator(list(range(7)), batch_size=3)
        assert len(it) == 3

    def test_invalid_batch_size_raises(self):
        with pytest.raises(ValueError, match="batch_size"):
            BatchIterator([1], batch_size=0)

    def test_shuffle_reproducibility(self):
        data = list(range(20))
        batches1 = list(BatchIterator(data, batch_size=5, shuffle=True, random_state=0))
        batches2 = list(BatchIterator(data, batch_size=5, shuffle=True, random_state=0))
        assert batches1 == batches2

    def test_multiple_iterations(self):
        data = list(range(6))
        it = BatchIterator(data, batch_size=3, shuffle=False)
        run1 = list(it)
        run2 = list(it)
        # Both runs should still cover all data
        assert sorted(x for b in run1 for x in b) == data
        assert sorted(x for b in run2 for x in b) == data


# ── Vocabulary ──


class TestVocabulary:
    def test_build_and_encode(self):
        vocab = Vocabulary()
        vocab.build(["a", "b", "c", "a", "b", "a"])
        encoded = vocab.encode(["a", "c", "z"])
        assert encoded[0] == vocab.token2idx["a"]
        assert encoded[2] == vocab.token2idx[Vocabulary.UNK]

    def test_decode_roundtrip(self):
        vocab = Vocabulary()
        vocab.build(["x", "y", "z"])
        tokens = ["x", "y"]
        assert vocab.decode(vocab.encode(tokens)) == tokens

    def test_special_tokens_present(self):
        vocab = Vocabulary()
        vocab.build(["hello"])
        assert Vocabulary.PAD in vocab
        assert Vocabulary.UNK in vocab

    def test_max_size(self):
        vocab = Vocabulary(max_size=4)
        vocab.build(["a"] * 10 + ["b"] * 5 + ["c"] * 3 + ["d"] * 1)
        assert len(vocab) == 4  # PAD, UNK, a, b

    def test_min_freq(self):
        vocab = Vocabulary(min_freq=3)
        vocab.build(["a"] * 5 + ["b"] * 2 + ["c"] * 1)
        assert "a" in vocab
        assert "b" not in vocab  # freq < 3
        assert "c" not in vocab

    def test_contains(self):
        vocab = Vocabulary()
        vocab.build(["foo", "bar"])
        assert "foo" in vocab
        assert "xyz" not in vocab

    def test_len_includes_specials(self):
        vocab = Vocabulary()
        vocab.build(["a", "b"])
        assert len(vocab) == 4  # PAD, UNK, a, b

    def test_empty_build(self):
        vocab = Vocabulary()
        vocab.build([])
        assert len(vocab) == 2  # PAD, UNK
