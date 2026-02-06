"""Type definitions for the SALE auction system."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class AgentInfo(BaseModel):
    """Registered agent with pricing information."""
    model_config = {"frozen": True}

    name: str = Field(description="Agent display name (e.g., 'haiku', 'sonnet', 'opus')")
    model_id: str = Field(description="Anthropic model ID")
    price_per_mt_input: float = Field(description="Price per million input tokens in USD")
    price_per_mt_output: float = Field(description="Price per million output tokens in USD")

    @property
    def effective_price(self) -> float:
        """Effective price per million tokens assuming 4:1 input:output ratio (from paper)."""
        return (4 * self.price_per_mt_input + self.price_per_mt_output) / 5


class StrategyBid(BaseModel):
    """A strategic plan submitted as a bid by an agent."""
    model_config = {"frozen": True}

    bid_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent_name: str
    task_description: str
    strategy_text: str
    token_count: int = Field(description="Estimated token count of strategy")
    is_refined: bool = Field(default=False, description="Whether this is a memory-refined bid")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class JuryScore(BaseModel):
    """A jury evaluation of a strategy bid."""
    model_config = {"frozen": True}

    judge_agent: str = Field(description="Name of the judging agent")
    bid_id: str = Field(description="ID of the bid being scored")
    score: float = Field(description="Score from 1-10", ge=1, le=10)
    reasoning: str = Field(default="", description="Brief reasoning for the score")


class ScoredBid(BaseModel):
    """A bid with computed cost and value scores."""
    model_config = {"frozen": True}

    bid: StrategyBid
    cost: float = Field(description="C_{t,i} = w_c * price * |strategy|")
    value: float = Field(description="V_{t,i} = w_h * H(s) + w_j * mean(jury_scores)")
    cost_minus_value: float = Field(description="C - V, lower is better")
    entropy: float = Field(description="Normalized Shannon entropy of strategy text")
    jury_scores: list[JuryScore] = Field(default_factory=list)


class AuctionResult(BaseModel):
    """Complete result of a SALE auction."""

    auction_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    task_description: str
    winner: ScoredBid
    all_bids: list[ScoredBid] = Field(default_factory=list)
    refined_bids: list[ScoredBid] = Field(default_factory=list)
    provisional_winner_agent: str = Field(description="Agent name of provisional winner before refinement")
    final_winner_agent: str = Field(description="Agent name of final winner")
    memory_examples_used: int = Field(default=0, description="Number of memory examples used for refinement")
    total_auction_tokens: int = Field(default=0, description="Total tokens consumed by the auction process itself")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TaskOutcome(BaseModel):
    """Outcome of executing the winning strategy."""
    model_config = {"frozen": True}

    success: bool
    details: str = ""


class MemoryRecord(BaseModel):
    """A stored auction record for memory-based refinement."""

    auction_id: str
    task_description: str
    bids: list[dict[str, Any]] = Field(description="Serialized bids with agent names and strategy texts")
    winner_agent: str
    winner_strategy: str
    outcome: TaskOutcome | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
