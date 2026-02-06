"""Tests for value estimation."""

import math

from sale_mcp.auction.value import compute_entropy, compute_value, normalize_jury_scores


class TestComputeEntropy:
    def test_empty_string(self):
        assert compute_entropy("") == 0.0

    def test_single_char(self):
        assert compute_entropy("a") == 0.0

    def test_repeated_char(self):
        assert compute_entropy("aaaaaaa") == 0.0

    def test_two_equal_chars(self):
        # "ab" -> each char has p=0.5, entropy = 1.0 bit, max_entropy = 1.0 bit
        result = compute_entropy("ab")
        assert abs(result - 1.0) < 0.01

    def test_high_entropy(self):
        # Many unique characters -> high entropy
        text = "abcdefghijklmnopqrstuvwxyz"
        result = compute_entropy(text)
        assert result > 0.9  # Should be close to 1.0

    def test_low_entropy(self):
        # Mostly one character -> lower entropy than diverse text
        text = "aaaaab"
        diverse_text = "abcdefghijklmnopqrstuvwxyz"
        assert compute_entropy(text) < compute_entropy(diverse_text)

    def test_normalized_range(self):
        # All results should be in [0, 1]
        texts = ["hello world", "aaabbb", "the quick brown fox", "x" * 100]
        for text in texts:
            result = compute_entropy(text)
            assert 0.0 <= result <= 1.0


class TestNormalizeJuryScores:
    def test_empty_scores(self):
        assert normalize_jury_scores([]) == 0.0

    def test_max_scores(self):
        result = normalize_jury_scores([10.0, 10.0, 10.0])
        assert abs(result - 1.0) < 0.001

    def test_min_scores(self):
        result = normalize_jury_scores([1.0, 1.0, 1.0])
        assert abs(result - 0.1) < 0.001

    def test_mixed_scores(self):
        result = normalize_jury_scores([5.0, 5.0])
        assert abs(result - 0.5) < 0.001


class TestComputeValue:
    def test_basic_value(self):
        value = compute_value(
            entropy=0.8,
            jury_scores=[8.0, 7.0, 9.0],
            w_h=0.3,
            w_j=0.7,
        )
        expected_jury = (8.0 + 7.0 + 9.0) / (3 * 10.0)
        expected = 0.3 * 0.8 + 0.7 * expected_jury
        assert abs(value - expected) < 0.001

    def test_zero_weights(self):
        value = compute_value(
            entropy=0.9,
            jury_scores=[10.0],
            w_h=0.0,
            w_j=0.0,
        )
        assert value == 0.0

    def test_entropy_only(self):
        value = compute_value(
            entropy=0.5,
            jury_scores=[],
            w_h=1.0,
            w_j=0.0,
        )
        assert abs(value - 0.5) < 0.001

    def test_jury_only(self):
        value = compute_value(
            entropy=0.0,
            jury_scores=[10.0, 10.0],
            w_h=0.0,
            w_j=1.0,
        )
        assert abs(value - 1.0) < 0.001
