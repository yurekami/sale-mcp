"""Winner selection for SALE auctions.

Selects the agent whose bid achieves the optimal cost-value tradeoff:
winner = argmin_i(C_{t,i} - V_{t,i})
"""

from __future__ import annotations

from sale_mcp.auction.types import ScoredBid


def select_winner(scored_bids: list[ScoredBid]) -> ScoredBid:
    """Select the bid with the lowest cost-minus-value.
    
    Ties broken by lower agent cost (prefer cheaper agent).
    
    Args:
        scored_bids: List of bids with computed cost and value scores.
        
    Returns:
        The winning ScoredBid.
        
    Raises:
        ValueError: If scored_bids is empty.
    """
    if not scored_bids:
        raise ValueError("Cannot select winner from empty bid list")
    
    return min(scored_bids, key=lambda b: (b.cost_minus_value, b.cost))


def get_cheaper_agents(
    scored_bids: list[ScoredBid],
    provisional_winner: ScoredBid,
    agent_prices: dict[str, float],
) -> list[ScoredBid]:
    """Get bids from agents cheaper than the provisional winner.
    
    These agents are eligible for memory-based strategy refinement.
    
    Args:
        scored_bids: All scored bids.
        provisional_winner: The provisionally selected winner.
        agent_prices: Mapping of agent name to effective price.
        
    Returns:
        List of ScoredBids from agents cheaper than the provisional winner.
    """
    winner_price = agent_prices.get(provisional_winner.bid.agent_name, float("inf"))
    return [
        sb for sb in scored_bids
        if agent_prices.get(sb.bid.agent_name, float("inf")) < winner_price
    ]
