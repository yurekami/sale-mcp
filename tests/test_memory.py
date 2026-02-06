"""Tests for auction memory store and TF-IDF retriever."""

from pathlib import Path

import pytest

from sale_mcp.auction.types import MemoryRecord, TaskOutcome
from sale_mcp.memory.store import AuctionMemoryStore
from sale_mcp.memory.retriever import TFIDFRetriever


class TestAuctionMemoryStore:
    def test_empty_store(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=10)
        records = store.get_all_records()
        assert records == []

    def test_save_and_retrieve(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=10)
        record = MemoryRecord(
            auction_id="test-001",
            task_description="Find the capital of France",
            bids=[
                {"agent_name": "cheap", "strategy_text": "Search web"},
                {"agent_name": "expensive", "strategy_text": "Analyze geography"},
            ],
            winner_agent="cheap",
            winner_strategy="Search web",
        )
        store.save_record(record)
        records = store.get_all_records()
        assert len(records) == 1
        assert records[0].auction_id == "test-001"

    def test_fifo_eviction(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=3)
        for i in range(5):
            store.save_record(MemoryRecord(
                auction_id=f"test-{i:03d}",
                task_description=f"Task {i}",
                bids=[],
                winner_agent="agent",
                winner_strategy="strategy",
            ))
        records = store.get_all_records()
        assert len(records) == 3
        assert records[0].auction_id == "test-002"  # Oldest surviving

    def test_record_outcome(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=10)
        store.save_record(MemoryRecord(
            auction_id="test-001",
            task_description="Test task",
            bids=[],
            winner_agent="agent",
            winner_strategy="plan",
        ))
        result = store.record_outcome(
            "test-001",
            TaskOutcome(success=True, details="Task completed"),
        )
        assert result is True
        records = store.get_all_records()
        assert records[0].outcome is not None
        assert records[0].outcome.success is True

    def test_record_outcome_not_found(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=10)
        result = store.record_outcome(
            "nonexistent",
            TaskOutcome(success=False),
        )
        assert result is False

    def test_stats(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=10)
        for i in range(3):
            winner = "cheap" if i < 2 else "expensive"
            store.save_record(MemoryRecord(
                auction_id=f"test-{i:03d}",
                task_description=f"Task {i}",
                bids=[
                    {"agent_name": "cheap", "strategy_text": "plan"},
                    {"agent_name": "expensive", "strategy_text": "plan"},
                ],
                winner_agent=winner,
                winner_strategy="plan",
            ))
        stats = store.get_stats()
        assert stats["total_records"] == 3
        assert stats["win_counts"]["cheap"] == 2
        assert stats["win_counts"]["expensive"] == 1

    def test_clear(self, tmp_path: Path):
        store = AuctionMemoryStore(tmp_path / ".sale", max_size=10)
        store.save_record(MemoryRecord(
            auction_id="test-001",
            task_description="Test",
            bids=[],
            winner_agent="agent",
            winner_strategy="plan",
        ))
        store.clear()
        assert store.get_all_records() == []


class TestTFIDFRetriever:
    def _make_records(self) -> list[MemoryRecord]:
        return [
            MemoryRecord(
                auction_id="r1",
                task_description="Find the population of Tokyo Japan",
                bids=[
                    {"agent_name": "a", "strategy_text": "search web for population"},
                    {"agent_name": "b", "strategy_text": "use geography database"},
                ],
                winner_agent="a",
                winner_strategy="search web for population",
            ),
            MemoryRecord(
                auction_id="r2",
                task_description="Write a Python function to sort a list",
                bids=[
                    {"agent_name": "a", "strategy_text": "use builtin sort"},
                    {"agent_name": "b", "strategy_text": "implement quicksort"},
                ],
                winner_agent="b",
                winner_strategy="implement quicksort",
            ),
            MemoryRecord(
                auction_id="r3",
                task_description="What is the capital city of France",
                bids=[
                    {"agent_name": "a", "strategy_text": "search for France capital"},
                    {"agent_name": "b", "strategy_text": "recall from knowledge"},
                ],
                winner_agent="a",
                winner_strategy="search for France capital",
            ),
        ]

    def test_empty_retriever(self):
        retriever = TFIDFRetriever()
        retriever.fit([])
        results = retriever.retrieve("any query")
        assert results == []

    def test_retrieve_similar(self):
        retriever = TFIDFRetriever()
        records = self._make_records()
        retriever.fit(records)

        # Query about geography should match geography records over coding
        results = retriever.retrieve("What is the population of a city", k=2)
        assert len(results) == 2
        # Both top results should be geography-related (r1 or r3), not coding (r2)
        top_ids = {results[0][0].auction_id, results[1][0].auction_id}
        assert "r2" not in top_ids
        assert results[0][1] > 0  # Positive similarity

    def test_retrieve_coding(self):
        retriever = TFIDFRetriever()
        records = self._make_records()
        retriever.fit(records)

        results = retriever.retrieve("Write Python code to sort numbers", k=1)
        assert len(results) == 1
        assert results[0][0].auction_id == "r2"

    def test_contrastive_examples(self):
        retriever = TFIDFRetriever()
        records = self._make_records()
        retriever.fit(records)

        examples = retriever.get_contrastive_examples(
            "Find population of a country", "b", k=2,
        )
        assert len(examples) > 0
        for ex in examples:
            assert "past_task" in ex
            assert "losing_strategy" in ex
            assert "winning_strategy" in ex

    def test_k_limits_results(self):
        retriever = TFIDFRetriever()
        records = self._make_records()
        retriever.fit(records)

        results = retriever.retrieve("test query", k=1)
        assert len(results) <= 1
