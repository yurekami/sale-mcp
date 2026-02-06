"""JSON-based auction memory persistence.

Stores auction records for memory-based strategy refinement.
Uses atomic writes (tmp + rename) for corruption safety on Windows.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from sale_mcp.auction.types import MemoryRecord, TaskOutcome

logger = logging.getLogger(__name__)


class AuctionMemoryStore:
    """Persistent store for auction records using JSON files."""

    def __init__(self, sale_dir: Path, max_size: int = 1000) -> None:
        self._sale_dir = sale_dir
        self._max_size = max_size
        self._memory_file = sale_dir / "memory.json"
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        """Create .sale directory if it doesn't exist."""
        self._sale_dir.mkdir(parents=True, exist_ok=True)

    def _read_records(self) -> list[dict[str, Any]]:
        """Read all records from the memory file."""
        if not self._memory_file.exists():
            return []
        try:
            text = self._memory_file.read_text(encoding="utf-8")
            if not text.strip():
                return []
            data = json.loads(text)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to read memory file: %s", e)
            return []

    def _write_records(self, records: list[dict[str, Any]]) -> None:
        """Write records atomically (write to tmp, then rename)."""
        self._ensure_dir()
        # Write to temp file first, then rename for atomicity
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self._sale_dir), suffix=".tmp", prefix="memory_",
        )
        try:
            import os
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, default=str)
            # On Windows, must remove target before rename
            if self._memory_file.exists():
                self._memory_file.unlink()
            Path(tmp_path).rename(self._memory_file)
        except Exception:
            # Clean up temp file on failure
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def save_record(self, record: MemoryRecord) -> None:
        """Save an auction record to memory.

        Applies FIFO eviction if memory exceeds max_size.
        """
        records = self._read_records()
        records.append(record.model_dump(mode="json"))

        # FIFO eviction
        if len(records) > self._max_size:
            records = records[-self._max_size:]

        self._write_records(records)

    def get_all_records(self) -> list[MemoryRecord]:
        """Get all stored auction records."""
        raw = self._read_records()
        results = []
        for r in raw:
            try:
                results.append(MemoryRecord(**r))
            except Exception as e:
                logger.warning("Skipping malformed record: %s", e)
        return results

    def record_outcome(self, auction_id: str, outcome: TaskOutcome) -> bool:
        """Record the outcome of a completed auction.

        Returns True if the auction was found and updated.
        """
        records = self._read_records()
        found = False
        for record in records:
            if record.get("auction_id") == auction_id:
                record["outcome"] = outcome.model_dump(mode="json")
                found = True
                break
        if found:
            self._write_records(records)
        return found

    def get_stats(self) -> dict[str, Any]:
        """Get memory statistics."""
        records = self.get_all_records()
        if not records:
            return {
                "total_records": 0,
                "records_with_outcomes": 0,
                "win_rates": {},
            }

        win_counts: dict[str, int] = {}
        total_per_agent: dict[str, int] = {}
        outcomes_count = 0

        for r in records:
            agent = r.winner_agent
            win_counts[agent] = win_counts.get(agent, 0) + 1
            # Count all agents that bid
            for bid in r.bids:
                name = bid.get("agent_name", "")
                if name:
                    total_per_agent[name] = total_per_agent.get(name, 0) + 1
            if r.outcome is not None:
                outcomes_count += 1

        win_rates = {
            agent: count / len(records)
            for agent, count in win_counts.items()
        }

        return {
            "total_records": len(records),
            "records_with_outcomes": outcomes_count,
            "win_rates": win_rates,
            "win_counts": win_counts,
            "max_size": self._max_size,
        }

    def clear(self) -> None:
        """Clear all memory records."""
        self._write_records([])
