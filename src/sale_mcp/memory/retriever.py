"""TF-IDF based similarity retrieval for auction memory.

Uses a simple TF-IDF vectorizer with cosine similarity to find
similar past tasks without requiring external embedding models.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from sale_mcp.auction.types import MemoryRecord


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r'\b\w+\b', text.lower())


def _compute_tf(tokens: list[str]) -> dict[str, float]:
    """Compute term frequency for a document."""
    counts = Counter(tokens)
    total = len(tokens)
    if total == 0:
        return {}
    return {term: count / total for term, count in counts.items()}


def _compute_idf(documents: list[list[str]]) -> dict[str, float]:
    """Compute inverse document frequency across a corpus."""
    n_docs = len(documents)
    if n_docs == 0:
        return {}

    doc_freq: dict[str, int] = {}
    for doc in documents:
        unique_terms = set(doc)
        for term in unique_terms:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    return {
        term: math.log((n_docs + 1) / (df + 1)) + 1
        for term, df in doc_freq.items()
    }


def _tfidf_vector(tf: dict[str, float], idf: dict[str, float]) -> dict[str, float]:
    """Compute TF-IDF vector."""
    return {term: tf_val * idf.get(term, 0) for term, tf_val in tf.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors."""
    common_terms = set(vec_a.keys()) & set(vec_b.keys())
    if not common_terms:
        return 0.0

    dot_product = sum(vec_a[t] * vec_b[t] for t in common_terms)
    norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


class TFIDFRetriever:
    """Retrieves similar past tasks using TF-IDF cosine similarity."""

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []
        self._tokenized_docs: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._tfidf_vectors: list[dict[str, float]] = []

    def fit(self, records: list[MemoryRecord]) -> None:
        """Build TF-IDF index from memory records."""
        self._records = list(records)
        self._tokenized_docs = [
            _tokenize(r.task_description) for r in records
        ]
        self._idf = _compute_idf(self._tokenized_docs)
        self._tfidf_vectors = [
            _tfidf_vector(_compute_tf(doc), self._idf)
            for doc in self._tokenized_docs
        ]

    def retrieve(
        self,
        query_task: str,
        k: int = 5,
    ) -> list[tuple[MemoryRecord, float]]:
        """Find the k most similar past tasks.

        Args:
            query_task: Task description to find similar records for.
            k: Number of results to return.

        Returns:
            List of (MemoryRecord, similarity_score) tuples, sorted by similarity descending.
        """
        if not self._records:
            return []

        query_tokens = _tokenize(query_task)
        query_tf = _compute_tf(query_tokens)
        query_vec = _tfidf_vector(query_tf, self._idf)

        scored = [
            (record, _cosine_similarity(query_vec, doc_vec))
            for record, doc_vec in zip(self._records, self._tfidf_vectors)
        ]

        scored.sort(key=lambda x: x[1], reverse=True)
        actual_k = min(k, len(scored))
        return scored[:actual_k]

    def get_contrastive_examples(
        self,
        query_task: str,
        agent_name: str,
        k: int = 5,
    ) -> list[dict[str, str]]:
        """Get contrastive (losing, winning) strategy pairs for refinement.

        For each similar past task, returns the agent's losing strategy
        paired with the winning strategy, formatted for contrastive prompting.

        Args:
            query_task: Current task description.
            agent_name: Name of the agent being refined.
            k: Max number of examples.

        Returns:
            List of dicts with keys: past_task, losing_strategy, winning_strategy.
        """
        similar = self.retrieve(query_task, k=k)
        examples = []

        for record, _sim in similar:
            winner_strategy = record.winner_strategy
            # Find this agent's bid (or any non-winning bid)
            losing_strategy = ""
            for bid in record.bids:
                bid_agent = bid.get("agent_name", "")
                bid_text = bid.get("strategy_text", "")
                if bid_agent == agent_name and bid_text != winner_strategy:
                    losing_strategy = bid_text
                    break

            # If agent didn't bid on this task, use any losing bid
            if not losing_strategy:
                for bid in record.bids:
                    bid_text = bid.get("strategy_text", "")
                    if bid_text != winner_strategy:
                        losing_strategy = bid_text
                        break

            if losing_strategy and winner_strategy:
                examples.append({
                    "past_task": record.task_description,
                    "losing_strategy": losing_strategy,
                    "winning_strategy": winner_strategy,
                })

        return examples
