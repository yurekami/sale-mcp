"""Cost estimation for SALE auction bids.

Implements: C_{t,i} = w_c * π(a_i) * |s_{t,i}|

Where:
- π(a_i) is the effective price per million tokens for agent a_i
- |s_{t,i}| is the token count of strategy s
- w_c is a tunable cost weight
"""

from __future__ import annotations

import math


def estimate_token_count(text: str) -> int:
    """Estimate token count from text using character/4 heuristic.

    This avoids depending on a specific tokenizer while providing
    a reasonable approximation for English text.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def compute_cost(effective_price: float, token_count: int, w_c: float) -> float:
    """Compute the cost score for a bid.

    Args:
        effective_price: Agent's effective price per million tokens (π(a_i))
        token_count: Strategy length in tokens (|s_{t,i}|)
        w_c: Cost weight

    Returns:
        Cost score C_{t,i} = w_c * effective_price * token_count
        Normalized by dividing token_count by 1M to keep values in reasonable range.
    """
    return w_c * effective_price * (token_count / 1_000_000)
