"""FastMCP server exposing SALE auction functionality as MCP tools.

All agent routing decisions flow through the Strategic Agent Labor Economics
(SALE) auction: agents bid with strategic plans, scored by cost-value tradeoff,
with memory from past auctions refining strategies over time.
"""

from __future__ import annotations

import logging
from typing import Any

from mcp.server.fastmcp import FastMCP

from anthropic import Anthropic

from sale_mcp.auction.engine import AuctionEngine
from sale_mcp.auction.types import AgentInfo, TaskOutcome
from sale_mcp.agents.registry import AgentRegistry
from sale_mcp.config import SaleConfig, load_config

logger = logging.getLogger(__name__)

mcp = FastMCP("sale")

# ---------------------------------------------------------------------------
# Lazy-initialized shared state
# ---------------------------------------------------------------------------

_config: SaleConfig | None = None
_registry: AgentRegistry | None = None
_client: Anthropic | None = None
_engine: AuctionEngine | None = None


def _get_config() -> SaleConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def _get_registry() -> AgentRegistry:
    global _registry
    if _registry is None:
        _registry = AgentRegistry()
    return _registry


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=_get_config().anthropic_api_key)
    return _client


def _get_engine() -> AuctionEngine:
    global _engine
    if _engine is None:
        _engine = AuctionEngine(_get_config(), _get_registry(), _get_client())
    return _engine


def _rebuild_engine() -> None:
    """Rebuild the auction engine after config or registry changes."""
    global _engine
    _engine = AuctionEngine(_get_config(), _get_registry(), _get_client())


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def sale_run_auction(
    task: str,
    context: str = "",
) -> dict[str, Any]:
    """Run a SALE auction to select the best agent and strategy for a task.

    Agents bid with strategic plans, scored by cost-value tradeoff.
    Memory from past auctions helps refine strategies over time.

    Args:
        task: Description of the task to route.
        context: Optional additional context about the task.
    """
    try:
        engine = _get_engine()
        result = await engine.run_auction(
            task_description=task,
            context=context,
        )

        # Summarize all bids for the response
        all_bids_summary = [
            {
                "agent": sb.bid.agent_name,
                "bid_id": sb.bid.bid_id,
                "cost": round(sb.cost, 6),
                "value": round(sb.value, 6),
                "cost_minus_value": round(sb.cost_minus_value, 6),
                "token_count": sb.bid.token_count,
                "is_refined": sb.bid.is_refined,
                "jury_mean": (
                    round(
                        sum(js.score for js in sb.jury_scores) / len(sb.jury_scores), 2
                    )
                    if sb.jury_scores
                    else 0.0
                ),
            }
            for sb in result.all_bids
        ]

        # Include refined bids in the summary
        refined_bids_summary = [
            {
                "agent": sb.bid.agent_name,
                "bid_id": sb.bid.bid_id,
                "cost": round(sb.cost, 6),
                "value": round(sb.value, 6),
                "cost_minus_value": round(sb.cost_minus_value, 6),
                "token_count": sb.bid.token_count,
                "is_refined": sb.bid.is_refined,
                "jury_mean": (
                    round(
                        sum(js.score for js in sb.jury_scores) / len(sb.jury_scores), 2
                    )
                    if sb.jury_scores
                    else 0.0
                ),
            }
            for sb in result.refined_bids
        ]

        return {
            "auction_id": result.auction_id,
            "winner": {
                "agent": result.final_winner_agent,
                "strategy": result.winner.bid.strategy_text,
                "cost": round(result.winner.cost, 6),
                "value": round(result.winner.value, 6),
                "cost_minus_value": round(result.winner.cost_minus_value, 6),
            },
            "provisional_winner": result.provisional_winner_agent,
            "all_bids": all_bids_summary,
            "refined_bids": refined_bids_summary,
            "memory_examples_used": result.memory_examples_used,
            "total_auction_tokens": result.total_auction_tokens,
        }

    except ValueError as exc:
        return {"error": str(exc), "error_type": "validation"}
    except Exception as exc:
        logger.exception("Auction failed for task: %.80s", task)
        return {"error": str(exc), "error_type": "auction_failure"}


@mcp.tool()
def sale_record_outcome(
    auction_id: str,
    success: bool,
    details: str = "",
) -> dict[str, Any]:
    """Record the outcome of a task that was routed via SALE auction.

    This feedback improves future auctions by populating the memory bank.

    Args:
        auction_id: The auction ID returned by sale_run_auction.
        success: Whether the task was completed successfully.
        details: Optional details about the outcome.
    """
    try:
        engine = _get_engine()
        outcome = TaskOutcome(success=success, details=details)
        found = engine.record_outcome(auction_id, outcome)

        if found:
            return {
                "recorded": True,
                "auction_id": auction_id,
                "success": success,
                "message": f"Outcome recorded for auction {auction_id}.",
            }
        return {
            "recorded": False,
            "auction_id": auction_id,
            "error": f"Auction '{auction_id}' not found in memory.",
            "error_type": "not_found",
        }

    except Exception as exc:
        logger.exception("Failed to record outcome for auction %s", auction_id)
        return {"error": str(exc), "error_type": "record_failure"}


@mcp.tool()
def sale_stats() -> dict[str, Any]:
    """Get SALE auction statistics including win rates and cost savings."""
    try:
        engine = _get_engine()
        stats = engine.get_stats()

        # Enrich with agent pricing context
        registry = _get_registry()
        agent_prices = registry.get_prices()

        # Compute cost savings estimate from win distribution
        win_rates = stats.get("win_rates", {})
        cheapest_agent = min(agent_prices, key=agent_prices.get) if agent_prices else None
        most_expensive_agent = (
            max(agent_prices, key=agent_prices.get) if agent_prices else None
        )

        return {
            "total_auctions": stats.get("total_records", 0),
            "auctions_with_outcomes": stats.get("records_with_outcomes", 0),
            "win_rates": win_rates,
            "win_counts": stats.get("win_counts", {}),
            "memory_capacity": stats.get("max_size", 0),
            "agent_prices": {
                name: round(price, 4) for name, price in agent_prices.items()
            },
            "cheapest_agent": cheapest_agent,
            "most_expensive_agent": most_expensive_agent,
        }

    except Exception as exc:
        logger.exception("Failed to retrieve stats")
        return {"error": str(exc), "error_type": "stats_failure"}


@mcp.tool()
def sale_query_memory(
    query: str,
    limit: int = 5,
) -> dict[str, Any]:
    """Search auction memory for similar past tasks.

    Args:
        query: Task description to search for.
        limit: Maximum number of results.
    """
    try:
        engine = _get_engine()
        memory_store = engine._memory
        records = memory_store.get_all_records()

        if not records:
            return {"results": [], "total_records": 0, "message": "No auction records in memory."}

        retriever = engine._retriever
        retriever.fit(records)
        similar = retriever.retrieve(query_task=query, k=limit)

        results = [
            {
                "auction_id": record.auction_id,
                "task_description": record.task_description,
                "winner_agent": record.winner_agent,
                "winner_strategy": record.winner_strategy,
                "similarity": round(score, 4),
                "outcome": (
                    {
                        "success": record.outcome.success,
                        "details": record.outcome.details,
                    }
                    if record.outcome is not None
                    else None
                ),
                "timestamp": record.timestamp.isoformat(),
            }
            for record, score in similar
        ]

        return {
            "results": results,
            "total_records": len(records),
            "query": query,
        }

    except Exception as exc:
        logger.exception("Failed to query memory for: %.80s", query)
        return {"error": str(exc), "error_type": "query_failure"}


@mcp.tool()
def sale_register_agent(
    name: str,
    model_id: str,
    price_per_mt_input: float,
    price_per_mt_output: float,
) -> dict[str, Any]:
    """Register a new agent in the SALE auction pool.

    Args:
        name: Agent display name.
        model_id: Model identifier for API calls.
        price_per_mt_input: Price per million input tokens (USD).
        price_per_mt_output: Price per million output tokens (USD).
    """
    try:
        agent = AgentInfo(
            name=name,
            model_id=model_id,
            price_per_mt_input=price_per_mt_input,
            price_per_mt_output=price_per_mt_output,
        )
        registry = _get_registry()
        registry.register(agent)

        # Rebuild the engine so it picks up the new agent pool
        _rebuild_engine()

        return {
            "registered": True,
            "agent": {
                "name": agent.name,
                "model_id": agent.model_id,
                "price_per_mt_input": agent.price_per_mt_input,
                "price_per_mt_output": agent.price_per_mt_output,
                "effective_price": round(agent.effective_price, 4),
            },
            "total_agents": len(registry),
        }

    except Exception as exc:
        logger.exception("Failed to register agent '%s'", name)
        return {"error": str(exc), "error_type": "registration_failure"}


@mcp.tool()
def sale_list_agents() -> dict[str, Any]:
    """List all agents registered in the SALE auction pool."""
    try:
        registry = _get_registry()
        agents = registry.list_agents()

        return {
            "agents": [
                {
                    "name": agent.name,
                    "model_id": agent.model_id,
                    "price_per_mt_input": agent.price_per_mt_input,
                    "price_per_mt_output": agent.price_per_mt_output,
                    "effective_price": round(agent.effective_price, 4),
                }
                for agent in agents
            ],
            "total": len(agents),
        }

    except Exception as exc:
        logger.exception("Failed to list agents")
        return {"error": str(exc), "error_type": "list_failure"}


@mcp.tool()
def sale_configure(
    w_c: float | None = None,
    w_h: float | None = None,
    w_j: float | None = None,
    max_memory_size: int | None = None,
    retrieval_k: int | None = None,
) -> dict[str, Any]:
    """View or update SALE auction configuration.

    Pass parameters to update them. Call with no arguments to view current config.

    Args:
        w_c: Cost weight (higher = more cost-sensitive routing).
        w_h: Entropy weight in value function.
        w_j: Jury score weight in value function.
        max_memory_size: Maximum auction records to retain.
        retrieval_k: Number of similar past tasks to retrieve for refinement.
    """
    global _config

    try:
        config = _get_config()

        # If no parameters passed, return current config
        has_updates = any(
            param is not None
            for param in (w_c, w_h, w_j, max_memory_size, retrieval_k)
        )

        if not has_updates:
            return {
                "config": {
                    "w_c": config.w_c,
                    "w_h": config.w_h,
                    "w_j": config.w_j,
                    "max_memory_size": config.max_memory_size,
                    "retrieval_k": config.retrieval_k,
                    "min_auction_agents": config.min_auction_agents,
                    "strategy_max_tokens": config.strategy_max_tokens,
                    "jury_max_tokens": config.jury_max_tokens,
                    "project_dir": str(config.project_dir),
                },
                "updated": False,
            }

        # Build new config with updated values (SaleConfig is frozen)
        new_config = SaleConfig(
            anthropic_api_key=config.anthropic_api_key,
            project_dir=config.project_dir,
            w_c=w_c if w_c is not None else config.w_c,
            w_h=w_h if w_h is not None else config.w_h,
            w_j=w_j if w_j is not None else config.w_j,
            max_memory_size=(
                max_memory_size if max_memory_size is not None else config.max_memory_size
            ),
            retrieval_k=retrieval_k if retrieval_k is not None else config.retrieval_k,
            min_auction_agents=config.min_auction_agents,
            strategy_max_tokens=config.strategy_max_tokens,
            jury_max_tokens=config.jury_max_tokens,
        )

        _config = new_config
        _rebuild_engine()

        changes = {}
        if w_c is not None:
            changes["w_c"] = {"old": config.w_c, "new": new_config.w_c}
        if w_h is not None:
            changes["w_h"] = {"old": config.w_h, "new": new_config.w_h}
        if w_j is not None:
            changes["w_j"] = {"old": config.w_j, "new": new_config.w_j}
        if max_memory_size is not None:
            changes["max_memory_size"] = {
                "old": config.max_memory_size,
                "new": new_config.max_memory_size,
            }
        if retrieval_k is not None:
            changes["retrieval_k"] = {
                "old": config.retrieval_k,
                "new": new_config.retrieval_k,
            }

        return {
            "config": {
                "w_c": new_config.w_c,
                "w_h": new_config.w_h,
                "w_j": new_config.w_j,
                "max_memory_size": new_config.max_memory_size,
                "retrieval_k": new_config.retrieval_k,
                "min_auction_agents": new_config.min_auction_agents,
                "strategy_max_tokens": new_config.strategy_max_tokens,
                "jury_max_tokens": new_config.jury_max_tokens,
                "project_dir": str(new_config.project_dir),
            },
            "updated": True,
            "changes": changes,
        }

    except Exception as exc:
        logger.exception("Failed to configure SALE")
        return {"error": str(exc), "error_type": "config_failure"}
