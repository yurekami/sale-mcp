"""Core SALE auction engine.

Orchestrates the full Strategic Agent Labor Economics (SALE) pipeline:

1. Collect strategy bids from all registered agents
2. Compute costs for all bids using agent pricing
3. Run peer jury scoring (all agents score all bids)
4. Compute values for all bids (entropy + jury)
5. Select provisional winner via argmin(C - V)
6. Retrieve contrastive memory examples for cheaper agents
7. Generate refined bids using memory-based learning
8. Re-score refined bids with jury evaluation
9. Select final winner from provisional + refined bids
10. Store auction record in memory for future refinement
"""

from __future__ import annotations

import logging
from typing import Any

from anthropic import Anthropic

from sale_mcp.agents.jury import score_all_strategies
from sale_mcp.agents.registry import AgentRegistry
from sale_mcp.agents.strategy import generate_refined_strategy, generate_strategy
from sale_mcp.auction.cost import compute_cost, estimate_token_count
from sale_mcp.auction.selector import get_cheaper_agents, select_winner
from sale_mcp.auction.types import (
    AuctionResult,
    JuryScore,
    MemoryRecord,
    ScoredBid,
    StrategyBid,
    TaskOutcome,
)
from sale_mcp.auction.value import compute_entropy, compute_value
from sale_mcp.config import SaleConfig
from sale_mcp.memory.retriever import TFIDFRetriever
from sale_mcp.memory.store import AuctionMemoryStore

logger = logging.getLogger(__name__)


class AuctionEngine:
    """Core SALE auction engine.

    Orchestrates the full auction process:
    1. Collect strategy bids from all agents
    2. Compute costs for all bids
    3. Run jury scoring (all agents score all bids)
    4. Compute values for all bids
    5. Select provisional winner (argmin C-V)
    6. Retrieve memory examples for cheaper agents
    7. Generate refined bids if memory available
    8. Re-score refined bids
    9. Select final winner
    10. Store auction record in memory
    """

    def __init__(
        self,
        config: SaleConfig,
        registry: AgentRegistry,
        client: Anthropic,
    ) -> None:
        self._config = config
        self._registry = registry
        self._client = client
        self._memory = AuctionMemoryStore(
            sale_dir=config.sale_dir,
            max_size=config.max_memory_size,
        )
        self._retriever = TFIDFRetriever()

    def _score_bid(
        self,
        bid: StrategyBid,
        jury_scores: list[JuryScore],
    ) -> ScoredBid:
        """Compute cost, entropy, value, and cost-minus-value for a bid.

        Args:
            bid: The strategy bid to score.
            jury_scores: Jury evaluations for this bid.

        Returns:
            ScoredBid with all computed fields.
        """
        agent = self._registry.get(bid.agent_name)
        effective_price = agent.effective_price

        cost = compute_cost(effective_price, bid.token_count, self._config.w_c)
        entropy = compute_entropy(bid.strategy_text)
        raw_scores = [js.score for js in jury_scores]
        value = compute_value(entropy, raw_scores, self._config.w_h, self._config.w_j)

        return ScoredBid(
            bid=bid,
            cost=cost,
            value=value,
            cost_minus_value=cost - value,
            entropy=entropy,
            jury_scores=list(jury_scores),
        )

    def _estimate_auction_tokens(
        self,
        bids: list[StrategyBid],
        jury_agent_count: int,
        refined_bids: list[StrategyBid] | None = None,
    ) -> int:
        """Estimate total tokens consumed by the auction process.

        Accounts for strategy generation tokens, jury scoring tokens,
        and any refinement tokens.

        Args:
            bids: Initial strategy bids.
            jury_agent_count: Number of jury agents that scored.
            refined_bids: Optional refined strategy bids.

        Returns:
            Estimated total token count.
        """
        total = 0

        # Strategy generation: each bid's strategy text tokens
        for bid in bids:
            total += bid.token_count

        # Jury scoring: each judge scores each bid
        # Estimate jury response at ~64 tokens per score (JSON response)
        jury_response_estimate = 64
        total += len(bids) * jury_agent_count * jury_response_estimate

        # Refined strategies
        if refined_bids:
            for rbid in refined_bids:
                total += rbid.token_count
            # Re-scoring refined bids
            total += len(refined_bids) * jury_agent_count * jury_response_estimate

        return total

    async def run_auction(
        self,
        task_description: str,
        context: str = "",
    ) -> AuctionResult:
        """Run a full SALE auction for a task.

        Implements the complete SALE pipeline from the paper:
        1. Initial bids from all agents
        2. Cost-value scoring with jury evaluation
        3. Provisional winner selection
        4. Memory-based refinement for cheaper agents
        5. Final winner selection
        6. Memory storage

        Args:
            task_description: Description of the task to auction.
            context: Optional additional context for strategy generation.

        Returns:
            AuctionResult with the winner and all auction metadata.

        Raises:
            ValueError: If fewer than min_auction_agents produce valid bids.
        """
        agents = self._registry.list_agents()
        logger.info(
            "Starting SALE auction with %d agents for task: %.80s...",
            len(agents),
            task_description,
        )

        # ------------------------------------------------------------------
        # Step 1: Generate strategy bids from each agent
        # ------------------------------------------------------------------
        bids: list[StrategyBid] = []
        for agent in agents:
            try:
                bid = await generate_strategy(
                    client=self._client,
                    agent=agent,
                    task_description=task_description,
                    context=context,
                    max_tokens=self._config.strategy_max_tokens,
                )
                bids.append(bid)
                logger.info(
                    "Agent '%s' submitted bid %s (%d tokens)",
                    agent.name,
                    bid.bid_id,
                    bid.token_count,
                )
            except Exception as exc:
                logger.warning(
                    "Agent '%s' failed to generate strategy: %s",
                    agent.name,
                    exc,
                )

        if len(bids) < self._config.min_auction_agents:
            raise ValueError(
                f"Only {len(bids)} agents produced valid bids, "
                f"but min_auction_agents={self._config.min_auction_agents} required"
            )

        # ------------------------------------------------------------------
        # Step 2: Run jury scoring -- all agents score all bids
        # ------------------------------------------------------------------
        jury_agents = [self._registry.get(bid.agent_name) for bid in bids]
        jury_scores_by_bid = await score_all_strategies(
            client=self._client,
            jury_agents=jury_agents,
            bids=bids,
            max_tokens=self._config.jury_max_tokens,
        )
        logger.info(
            "Jury scoring complete: %d bids scored by %d judges",
            len(bids),
            len(jury_agents),
        )

        # ------------------------------------------------------------------
        # Step 3: Score all bids (cost + value)
        # ------------------------------------------------------------------
        scored_bids: list[ScoredBid] = []
        for bid in bids:
            bid_jury = jury_scores_by_bid.get(bid.bid_id, [])
            scored = self._score_bid(bid, bid_jury)
            scored_bids.append(scored)
            logger.info(
                "Bid %s (%s): cost=%.6f value=%.6f C-V=%.6f",
                bid.bid_id,
                bid.agent_name,
                scored.cost,
                scored.value,
                scored.cost_minus_value,
            )

        # ------------------------------------------------------------------
        # Step 4: Select provisional winner
        # ------------------------------------------------------------------
        provisional_winner = select_winner(scored_bids)
        provisional_winner_agent = provisional_winner.bid.agent_name
        logger.info(
            "Provisional winner: %s (bid %s, C-V=%.6f)",
            provisional_winner_agent,
            provisional_winner.bid.bid_id,
            provisional_winner.cost_minus_value,
        )

        # ------------------------------------------------------------------
        # Step 5: Memory-based refinement for cheaper agents
        # ------------------------------------------------------------------
        refined_scored: list[ScoredBid] = []
        memory_examples_used = 0

        memory_records = self._memory.get_all_records()
        if memory_records:
            self._retriever.fit(memory_records)
            agent_prices = self._registry.get_prices()
            cheaper_bids = get_cheaper_agents(
                scored_bids, provisional_winner, agent_prices,
            )

            if cheaper_bids:
                logger.info(
                    "Found %d cheaper agents eligible for refinement: %s",
                    len(cheaper_bids),
                    [sb.bid.agent_name for sb in cheaper_bids],
                )

            for cheaper_bid in cheaper_bids:
                agent_name = cheaper_bid.bid.agent_name
                examples = self._retriever.get_contrastive_examples(
                    query_task=task_description,
                    agent_name=agent_name,
                    k=self._config.retrieval_k,
                )

                if not examples:
                    logger.info(
                        "No contrastive examples found for agent '%s', skipping refinement",
                        agent_name,
                    )
                    continue

                memory_examples_used = max(memory_examples_used, len(examples))

                try:
                    agent = self._registry.get(agent_name)
                    refined_bid = await generate_refined_strategy(
                        client=self._client,
                        agent=agent,
                        task_description=task_description,
                        original_strategy=cheaper_bid.bid.strategy_text,
                        memory_examples=examples,
                        max_tokens=self._config.strategy_max_tokens,
                    )
                    logger.info(
                        "Agent '%s' generated refined bid %s (%d tokens) "
                        "using %d memory examples",
                        agent_name,
                        refined_bid.bid_id,
                        refined_bid.token_count,
                        len(examples),
                    )

                    # Score the refined bid with jury
                    refined_jury_scores = await score_all_strategies(
                        client=self._client,
                        jury_agents=jury_agents,
                        bids=[refined_bid],
                        max_tokens=self._config.jury_max_tokens,
                    )
                    refined_jury = refined_jury_scores.get(refined_bid.bid_id, [])
                    refined_scored_bid = self._score_bid(refined_bid, refined_jury)
                    refined_scored.append(refined_scored_bid)

                    logger.info(
                        "Refined bid %s (%s): cost=%.6f value=%.6f C-V=%.6f",
                        refined_bid.bid_id,
                        agent_name,
                        refined_scored_bid.cost,
                        refined_scored_bid.value,
                        refined_scored_bid.cost_minus_value,
                    )
                except Exception as exc:
                    logger.warning(
                        "Refinement failed for agent '%s': %s",
                        agent_name,
                        exc,
                    )
        else:
            logger.info("No memory records available, skipping refinement phase")

        # ------------------------------------------------------------------
        # Step 6: Select final winner from all candidates
        # ------------------------------------------------------------------
        all_candidates = list(scored_bids) + refined_scored
        final_winner = select_winner(all_candidates)
        final_winner_agent = final_winner.bid.agent_name

        if final_winner.bid.is_refined:
            logger.info(
                "Final winner changed to refined bid from '%s' "
                "(C-V improved from %.6f to %.6f)",
                final_winner_agent,
                provisional_winner.cost_minus_value,
                final_winner.cost_minus_value,
            )
        else:
            logger.info(
                "Final winner unchanged: '%s' (C-V=%.6f)",
                final_winner_agent,
                final_winner.cost_minus_value,
            )

        # ------------------------------------------------------------------
        # Step 7: Estimate total auction tokens
        # ------------------------------------------------------------------
        refined_raw_bids = [sb.bid for sb in refined_scored]
        total_auction_tokens = self._estimate_auction_tokens(
            bids=bids,
            jury_agent_count=len(jury_agents),
            refined_bids=refined_raw_bids if refined_raw_bids else None,
        )

        # ------------------------------------------------------------------
        # Step 8: Build auction result
        # ------------------------------------------------------------------
        result = AuctionResult(
            task_description=task_description,
            winner=final_winner,
            all_bids=scored_bids,
            refined_bids=refined_scored,
            provisional_winner_agent=provisional_winner_agent,
            final_winner_agent=final_winner_agent,
            memory_examples_used=memory_examples_used,
            total_auction_tokens=total_auction_tokens,
        )

        # ------------------------------------------------------------------
        # Step 9: Store auction record in memory for future refinement
        # ------------------------------------------------------------------
        serialized_bids: list[dict[str, Any]] = [
            {
                "agent_name": sb.bid.agent_name,
                "strategy_text": sb.bid.strategy_text,
                "bid_id": sb.bid.bid_id,
                "cost_minus_value": sb.cost_minus_value,
                "is_refined": sb.bid.is_refined,
            }
            for sb in all_candidates
        ]

        memory_record = MemoryRecord(
            auction_id=result.auction_id,
            task_description=task_description,
            bids=serialized_bids,
            winner_agent=final_winner_agent,
            winner_strategy=final_winner.bid.strategy_text,
        )
        self._memory.save_record(memory_record)
        logger.info(
            "Auction %s complete. Winner: %s | Tokens: %d | Memory examples: %d",
            result.auction_id,
            final_winner_agent,
            total_auction_tokens,
            memory_examples_used,
        )

        return result

    def record_outcome(self, auction_id: str, outcome: TaskOutcome) -> bool:
        """Record the outcome of a completed auction.

        This feedback is stored in memory and used to improve future
        contrastive examples -- outcomes mark which winning strategies
        actually succeeded in practice.

        Args:
            auction_id: The auction ID to record outcome for.
            outcome: The task execution outcome.

        Returns:
            True if the auction was found and updated.
        """
        found = self._memory.record_outcome(auction_id, outcome)
        if found:
            logger.info(
                "Recorded outcome for auction %s: success=%s",
                auction_id,
                outcome.success,
            )
        else:
            logger.warning(
                "Auction %s not found in memory, outcome not recorded",
                auction_id,
            )
        return found

    def get_stats(self) -> dict[str, Any]:
        """Get auction memory statistics.

        Returns:
            Dict with total_records, records_with_outcomes, win_rates,
            win_counts, and max_size.
        """
        return self._memory.get_stats()
