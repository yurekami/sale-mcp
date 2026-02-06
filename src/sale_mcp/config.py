"""Configuration management for SALE MCP server."""

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class SaleConfig(BaseModel, frozen=True):
    """SALE configuration loaded from environment variables."""

    anthropic_api_key: str = Field(description="Anthropic API key for LLM calls")
    project_dir: Path = Field(description="Project directory for SALE data")
    w_c: float = Field(default=1.0, description="Cost weight in value function")
    w_h: float = Field(default=0.3, description="Entropy weight in value function")
    w_j: float = Field(
        default=0.7,
        description="Jury weight in value function (distributed across jury members)",
    )
    max_memory_size: int = Field(
        default=1000, description="Maximum auction records to retain"
    )
    retrieval_k: int = Field(
        default=5, description="Number of similar past tasks to retrieve"
    )
    min_auction_agents: int = Field(
        default=2, description="Minimum agents needed to run auction"
    )
    strategy_max_tokens: int = Field(
        default=1024, description="Max tokens for strategy generation"
    )
    jury_max_tokens: int = Field(
        default=256, description="Max tokens for jury scoring"
    )

    @field_validator("anthropic_api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        """Ensure API key is not empty."""
        if not v or not v.strip():
            raise ValueError("anthropic_api_key cannot be empty")
        return v

    @field_validator("w_c", "w_h", "w_j")
    @classmethod
    def validate_weights(cls, v: float) -> float:
        """Ensure weights are non-negative."""
        if v < 0:
            raise ValueError("Weights must be non-negative")
        return v

    @field_validator("max_memory_size", "retrieval_k", "min_auction_agents")
    @classmethod
    def validate_positive_ints(cls, v: int) -> int:
        """Ensure integer fields are positive."""
        if v <= 0:
            raise ValueError("Value must be positive")
        return v

    @field_validator("strategy_max_tokens", "jury_max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        """Ensure max_tokens are positive."""
        if v <= 0:
            raise ValueError("max_tokens must be positive")
        return v

    @property
    def sale_dir(self) -> Path:
        """Return the .sale directory path."""
        return self.project_dir / ".sale"


def load_config(project_dir: Optional[Path] = None) -> SaleConfig:
    """
    Load configuration from environment variables.

    Args:
        project_dir: Optional project directory override. Defaults to SALE_PROJECT_DIR
                    env var or current working directory.

    Returns:
        SaleConfig instance with values from environment or defaults.

    Raises:
        ValueError: If required configuration (API key) is missing or invalid.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable is required but not set"
        )

    if project_dir is None:
        project_dir_str = os.environ.get("SALE_PROJECT_DIR")
        project_dir = Path(project_dir_str) if project_dir_str else Path.cwd()

    return SaleConfig(
        anthropic_api_key=api_key,
        project_dir=project_dir,
        w_c=float(os.environ.get("SALE_W_C", "1.0")),
        w_h=float(os.environ.get("SALE_W_H", "0.3")),
        w_j=float(os.environ.get("SALE_W_J", "0.7")),
        max_memory_size=int(os.environ.get("SALE_MAX_MEMORY_SIZE", "1000")),
        retrieval_k=int(os.environ.get("SALE_RETRIEVAL_K", "5")),
        min_auction_agents=int(os.environ.get("SALE_MIN_AUCTION_AGENTS", "2")),
        strategy_max_tokens=int(
            os.environ.get("SALE_STRATEGY_MAX_TOKENS", "1024")
        ),
        jury_max_tokens=int(os.environ.get("SALE_JURY_MAX_TOKENS", "256")),
    )
