"""Value estimation for SALE auction bids.

Implements: V_{t,i} = w_h * H(s_{t,i}) + w_j * mean(γ_j(s_{t,i}))

Where:
- H(s) is normalized Shannon entropy of the strategy text
- γ_j(s) are jury scores from peer agents
- w_h, w_j are tunable weights
"""

from __future__ import annotations

import math
from collections import Counter


def compute_entropy(text: str) -> float:
    """Compute normalized Shannon entropy of text over character distribution.

    Higher entropy indicates more diverse, information-rich content.
    Normalized to [0, 1] by dividing by log2 of alphabet size.

    Returns:
        Float in [0, 1]. Returns 0.0 for empty text.
    """
    if not text or len(text) < 2:
        return 0.0

    counts = Counter(text)
    total = len(text)
    unique = len(counts)

    if unique <= 1:
        return 0.0

    entropy = -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
    )

    max_entropy = math.log2(unique)
    if max_entropy == 0:
        return 0.0

    return entropy / max_entropy


def normalize_jury_scores(scores: list[float]) -> float:
    """Compute mean of jury scores, normalized to [0, 1].

    Jury scores are expected on a 1-10 scale.
    Returns mean normalized to [0, 1] by dividing by 10.

    Returns 0.0 if no scores provided.
    """
    if not scores:
        return 0.0
    return sum(scores) / (len(scores) * 10.0)


def compute_value(
    entropy: float,
    jury_scores: list[float],
    w_h: float,
    w_j: float,
) -> float:
    """Compute the value score for a bid.

    Args:
        entropy: Normalized Shannon entropy of strategy H(s), in [0, 1]
        jury_scores: Raw jury scores (1-10 scale)
        w_h: Entropy weight
        w_j: Jury weight

    Returns:
        Value score V_{t,i} = w_h * H(s) + w_j * mean_normalized(jury_scores)
    """
    normalized_jury = normalize_jury_scores(jury_scores)
    return w_h * entropy + w_j * normalized_jury
