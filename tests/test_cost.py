"""Tests for cost estimation."""

from sale_mcp.auction.cost import compute_cost, estimate_token_count


class TestEstimateTokenCount:
    def test_empty_string(self):
        assert estimate_token_count("") == 0

    def test_short_text(self):
        assert estimate_token_count("hi") == 1  # min 1

    def test_normal_text(self):
        text = "This is a normal sentence with some words."
        result = estimate_token_count(text)
        assert result == len(text) // 4

    def test_long_text(self):
        text = "word " * 1000
        result = estimate_token_count(text)
        assert result == len(text) // 4


class TestComputeCost:
    def test_basic_cost(self):
        # effective_price=1.0, token_count=1000, w_c=1.0
        cost = compute_cost(1.0, 1000, 1.0)
        assert cost == 1.0 * 1.0 * (1000 / 1_000_000)

    def test_cost_scales_with_price(self):
        cheap = compute_cost(1.0, 1000, 1.0)
        expensive = compute_cost(10.0, 1000, 1.0)
        assert expensive == 10 * cheap

    def test_cost_scales_with_tokens(self):
        short = compute_cost(1.0, 100, 1.0)
        long = compute_cost(1.0, 1000, 1.0)
        assert long == 10 * short

    def test_cost_scales_with_weight(self):
        low = compute_cost(1.0, 1000, 0.5)
        high = compute_cost(1.0, 1000, 2.0)
        assert high == 4 * low

    def test_zero_tokens(self):
        assert compute_cost(10.0, 0, 1.0) == 0.0
