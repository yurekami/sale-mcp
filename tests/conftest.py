"""Shared test fixtures for SALE MCP tests."""

from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

from sale_mcp.auction.types import AgentInfo, StrategyBid, JuryScore
from sale_mcp.agents.registry import AgentRegistry
from sale_mcp.config import SaleConfig


@pytest.fixture
def tmp_sale_dir(tmp_path: Path) -> Path:
    """Create a temporary .sale directory."""
    sale_dir = tmp_path / ".sale"
    sale_dir.mkdir()
    return sale_dir


@pytest.fixture
def sample_config(tmp_path: Path) -> SaleConfig:
    """Create a test config with tmp directory."""
    return SaleConfig(
        anthropic_api_key="test-key-123",
        project_dir=tmp_path,
        w_c=1.0,
        w_h=0.3,
        w_j=0.7,
        max_memory_size=100,
        retrieval_k=3,
        min_auction_agents=2,
        strategy_max_tokens=512,
        jury_max_tokens=128,
    )


@pytest.fixture
def sample_agents() -> list[AgentInfo]:
    """Create sample agent pool."""
    return [
        AgentInfo(
            name="cheap",
            model_id="test-cheap",
            price_per_mt_input=0.50,
            price_per_mt_output=2.50,
        ),
        AgentInfo(
            name="mid",
            model_id="test-mid",
            price_per_mt_input=3.00,
            price_per_mt_output=15.00,
        ),
        AgentInfo(
            name="expensive",
            model_id="test-expensive",
            price_per_mt_input=15.00,
            price_per_mt_output=75.00,
        ),
    ]


@pytest.fixture
def sample_registry(sample_agents: list[AgentInfo]) -> AgentRegistry:
    """Create a registry with sample agents."""
    return AgentRegistry(sample_agents)


@pytest.fixture
def sample_bids() -> list[StrategyBid]:
    """Create sample strategy bids."""
    return [
        StrategyBid(
            bid_id="bid-cheap",
            agent_name="cheap",
            task_description="Test task",
            strategy_text="Step 1: Do thing A. Step 2: Do thing B.",
            token_count=10,
        ),
        StrategyBid(
            bid_id="bid-mid",
            agent_name="mid",
            task_description="Test task",
            strategy_text="Step 1: Analyze the problem carefully. Step 2: Use tool X to search. Step 3: Synthesize findings. Step 4: Verify results.",
            token_count=25,
        ),
        StrategyBid(
            bid_id="bid-expensive",
            agent_name="expensive",
            task_description="Test task",
            strategy_text="Step 1: Deep analysis of requirements. Step 2: Multi-source research using tools A, B, C. Step 3: Cross-reference results. Step 4: Generate comprehensive answer. Step 5: Self-verify with additional tool calls.",
            token_count=45,
        ),
    ]


@pytest.fixture
def mock_anthropic_client() -> MagicMock:
    """Create a mock Anthropic client."""
    client = MagicMock()
    # Mock messages.create to return strategy text
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Step 1: Do this. Step 2: Do that. Step 3: Verify.")]
    client.messages.create.return_value = mock_response
    return client
