"""Strategy generation via LLM calls."""

from __future__ import annotations

import json
import logging

from anthropic import Anthropic

from sale_mcp.auction.cost import estimate_token_count
from sale_mcp.auction.types import AgentInfo, StrategyBid
from sale_mcp.prompts import format_refinement_prompt, format_strategy_prompt

logger = logging.getLogger(__name__)


async def generate_strategy(
    client: Anthropic,
    agent: AgentInfo,
    task_description: str,
    context: str = "",
    max_tokens: int = 1024,
) -> StrategyBid:
    """Generate a strategic plan bid from an agent.

    Args:
        client: Anthropic API client.
        agent: Agent info with model ID.
        task_description: The task to plan for.
        context: Optional additional context.
        max_tokens: Maximum tokens for strategy generation.

    Returns:
        StrategyBid with the generated plan.
    """
    prompt = format_strategy_prompt(task_description, context)

    response = client.messages.create(
        model=agent.model_id,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )

    strategy_text = response.content[0].text
    token_count = estimate_token_count(strategy_text)

    return StrategyBid(
        agent_name=agent.name,
        task_description=task_description,
        strategy_text=strategy_text,
        token_count=token_count,
    )


async def generate_refined_strategy(
    client: Anthropic,
    agent: AgentInfo,
    task_description: str,
    original_strategy: str,
    memory_examples: list[dict],
    max_tokens: int = 1024,
) -> StrategyBid:
    """Generate a refined strategy using contrastive memory examples.

    Args:
        client: Anthropic API client.
        agent: Agent info with model ID.
        task_description: The task to plan for.
        original_strategy: The agent's original strategy to refine.
        memory_examples: List of dicts with past_task, losing_strategy, winning_strategy.
        max_tokens: Maximum tokens for strategy generation.

    Returns:
        StrategyBid marked as refined.
    """
    prompt = format_refinement_prompt(
        task_description, original_strategy, memory_examples,
    )

    response = client.messages.create(
        model=agent.model_id,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )

    strategy_text = response.content[0].text
    token_count = estimate_token_count(strategy_text)

    return StrategyBid(
        agent_name=agent.name,
        task_description=task_description,
        strategy_text=strategy_text,
        token_count=token_count,
        is_refined=True,
    )
