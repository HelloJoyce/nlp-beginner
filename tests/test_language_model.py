"""Tests for nlp_beginner.language_model (perplexity and CharTokenizer)."""

import math

import pytest

from nlp_beginner.language_model import CharTokenizer, perplexity


# ── perplexity ──


class TestPerplexity:
    def test_uniform_distribution(self):
        # For a uniform distribution over 10 tokens, perplexity == 10
        log_probs = [math.log(1 / 10)] * 100
        pp = perplexity(log_probs)
        assert pp == pytest.approx(10.0, abs=1e-6)

    def test_perfect_model(self):
        log_probs = [math.log(1.0)] * 5  # all log(1) = 0
        assert perplexity(log_probs) == pytest.approx(1.0)

    def test_single_token(self):
        pp = perplexity([math.log(0.5)])
        assert pp == pytest.approx(2.0, abs=1e-6)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            perplexity([])

    def test_low_vs_high(self):
        # More confident model → lower perplexity
        high_conf = [math.log(0.9)] * 10
        low_conf = [math.log(0.1)] * 10
        assert perplexity(high_conf) < perplexity(low_conf)


# ── CharTokenizer ──


class TestCharTokenizer:
    def test_fit_creates_vocab(self):
        tok = CharTokenizer()
        tok.fit("abc")
        assert tok.vocab_size >= 5  # PAD, UNK + a, b, c

    def test_encode_decode_roundtrip(self):
        tok = CharTokenizer()
        tok.fit("hello world")
        text = "hello"
        assert tok.decode(tok.encode(text)) == text

    def test_unknown_char_maps_to_unk(self):
        tok = CharTokenizer()
        tok.fit("ab")
        encoded = tok.encode("z")
        assert encoded == [tok.char2idx[CharTokenizer.UNK]]

    def test_encode_before_fit_raises(self):
        tok = CharTokenizer()
        with pytest.raises(ValueError, match="fit"):
            tok.encode("hello")

    def test_decode_before_fit_raises(self):
        tok = CharTokenizer()
        with pytest.raises(ValueError, match="fit"):
            tok.decode([0])

    def test_special_tokens(self):
        tok = CharTokenizer()
        tok.fit("x")
        assert CharTokenizer.PAD in tok.char2idx
        assert CharTokenizer.UNK in tok.char2idx

    def test_vocab_size(self):
        tok = CharTokenizer()
        tok.fit("aab")  # unique chars: a, b
        assert tok.vocab_size == 4  # PAD, UNK, a, b

    def test_unicode_chars(self):
        tok = CharTokenizer()
        tok.fit("你好世界")
        encoded = tok.encode("你好")
        decoded = tok.decode(encoded)
        assert decoded == "你好"

    def test_whitespace_preserved(self):
        tok = CharTokenizer()
        tok.fit("a b")
        assert " " in tok.char2idx
        encoded = tok.encode("a b")
        assert tok.decode(encoded) == "a b"
