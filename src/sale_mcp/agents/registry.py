"""Agent pool management with pricing information."""

from __future__ import annotations

from sale_mcp.auction.types import AgentInfo

# Default Claude model pricing (USD per million tokens) as of early 2026
DEFAULT_AGENTS: list[AgentInfo] = [
    AgentInfo(
        name="haiku",
        model_id="claude-haiku-4-5-20251001",
        price_per_mt_input=0.80,
        price_per_mt_output=4.00,
    ),
    AgentInfo(
        name="sonnet",
        model_id="claude-sonnet-4-5-20250929",
        price_per_mt_input=3.00,
        price_per_mt_output=15.00,
    ),
    AgentInfo(
        name="opus",
        model_id="claude-opus-4-6",
        price_per_mt_input=15.00,
        price_per_mt_output=75.00,
    ),
]


class AgentRegistry:
    """Manages the pool of agents available for SALE auctions."""

    def __init__(self, agents: list[AgentInfo] | None = None) -> None:
        self._agents: dict[str, AgentInfo] = {}
        for agent in (agents or DEFAULT_AGENTS):
            self._agents[agent.name] = agent

    def register(self, agent: AgentInfo) -> None:
        """Register a new agent or update existing one."""
        self._agents[agent.name] = agent

    def unregister(self, name: str) -> bool:
        """Remove an agent. Returns True if found and removed."""
        return self._agents.pop(name, None) is not None

    def get(self, name: str) -> AgentInfo:
        """Get agent by name. Raises KeyError if not found."""
        if name not in self._agents:
            raise KeyError(f"Agent '{name}' not found in registry")
        return self._agents[name]

    def list_agents(self) -> list[AgentInfo]:
        """List all registered agents, sorted by effective price (cheapest first)."""
        return sorted(self._agents.values(), key=lambda a: a.effective_price)

    def get_prices(self) -> dict[str, float]:
        """Get mapping of agent names to effective prices."""
        return {name: agent.effective_price for name, agent in self._agents.items()}

    def __len__(self) -> int:
        return len(self._agents)
