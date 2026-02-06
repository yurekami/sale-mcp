"""Peer jury scoring for strategy bids."""

from __future__ import annotations

import json
import logging
import re

from anthropic import Anthropic

from sale_mcp.auction.types import AgentInfo, JuryScore, StrategyBid
from sale_mcp.prompts import format_jury_prompt

logger = logging.getLogger(__name__)


def _parse_jury_response(text: str) -> tuple[float, str]:
    """Parse score and reasoning from jury LLM response.

    Attempts JSON parse first, falls back to regex extraction.

    Returns:
        Tuple of (score, reasoning). Defaults to (5.0, "") on parse failure.
    """
    try:
        data = json.loads(text.strip())
        score = float(data.get("score", 5))
        reasoning = str(data.get("reasoning", ""))
        return (max(1.0, min(10.0, score)), reasoning)
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Fallback: extract score with regex
    match = re.search(r'"?score"?\s*[:=]\s*(\d+(?:\.\d+)?)', text)
    if match:
        score = float(match.group(1))
        return (max(1.0, min(10.0, score)), "")

    return (5.0, "Parse failure - default score")


async def score_strategy(
    client: Anthropic,
    judge_agent: AgentInfo,
    bid: StrategyBid,
    max_tokens: int = 256,
) -> JuryScore:
    """Have a judge agent score a strategy bid.

    Args:
        client: Anthropic API client.
        judge_agent: The agent acting as jury member.
        bid: The strategy bid to evaluate.
        max_tokens: Maximum tokens for jury response.

    Returns:
        JuryScore with the evaluation.
    """
    prompt = format_jury_prompt(bid.task_description, bid.strategy_text)

    response = client.messages.create(
        model=judge_agent.model_id,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )

    score, reasoning = _parse_jury_response(response.content[0].text)

    return JuryScore(
        judge_agent=judge_agent.name,
        bid_id=bid.bid_id,
        score=score,
        reasoning=reasoning,
    )


async def score_all_strategies(
    client: Anthropic,
    jury_agents: list[AgentInfo],
    bids: list[StrategyBid],
    max_tokens: int = 256,
) -> dict[str, list[JuryScore]]:
    """Have all jury agents score all strategy bids.

    Each agent scores every bid, including its own (self+peer evaluation
    as recommended by the SALE paper).

    Args:
        client: Anthropic API client.
        jury_agents: All agents acting as jury members.
        bids: All strategy bids to evaluate.
        max_tokens: Maximum tokens per jury response.

    Returns:
        Dict mapping bid_id to list of JuryScores.
    """
    scores: dict[str, list[JuryScore]] = {bid.bid_id: [] for bid in bids}

    for judge in jury_agents:
        for bid in bids:
            try:
                jury_score = await score_strategy(client, judge, bid, max_tokens)
                scores[bid.bid_id].append(jury_score)
            except Exception as e:
                logger.warning(
                    "Jury scoring failed for judge=%s bid=%s: %s",
                    judge.name, bid.bid_id, e,
                )
                scores[bid.bid_id].append(
                    JuryScore(
                        judge_agent=judge.name,
                        bid_id=bid.bid_id,
                        score=5.0,
                        reasoning=f"Scoring error: {e}",
                    )
                )

    return scores
