"""
SP3 — Hybrid Search Engine (RRF Merge + Autocut + Context Packer)
====================================================================
Combines vector search (Qdrant) and graph traversal (Neo4j) using
Reciprocal Rank Fusion (RRF) and provides a context packer for LLM prompts.

HOW TO RUN (CLI):
    cd /home/ankit/Downloads/amt_project
    python sp3_retrieval/run_retrieval.py \\
        --query "Which suppliers in Southeast Asia have labor violations in 2025?"

HOW TO USE (library):
    from sp3_retrieval.hybrid_search import HybridSearchEngine
    engine = HybridSearchEngine()
    results = engine.hybrid_search(query, top_k=15)
    context = engine.pack_context(results, max_tokens=6000)
"""

import asyncio
import logging
import numpy as np
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger("sp3.hybrid_search")

RRF_K = 60          # Standard RRF constant
MAX_TOKENS = 6000   # ~24,000 chars (1 token ≈ 4 chars)


def _rrf_score(rank: int) -> float:
    """Reciprocal Rank Fusion score for a given rank (1-indexed)."""
    return 1.0 / (rank + RRF_K)


class HybridSearchEngine:
    """
    Unified retrieval interface combining:
    - Qdrant vector search (semantic similarity)
    - Neo4j graph traversal (entity relationships)
    Merged via Reciprocal Rank Fusion (RRF).
    """

    def __init__(self):
        from sp3_retrieval.vector_store import VectorStore
        from sp3_retrieval.graph_retriever import GraphRetriever

        self.vector_store = VectorStore()
        self.graph_retriever = GraphRetriever()
        self._vs_ready = False

    def init_vector_store(self) -> bool:
        """Initialize and return True if Qdrant is ready."""
        if not self._vs_ready:
            self._vs_ready = self.vector_store.initialize()
        return self._vs_ready

    def vector_search(self, query: str, top_k: int = 20) -> List[Dict]:
        """Run semantic vector search with autocut."""
        if not self.init_vector_store():
            logger.warning("Vector store not initialized — returning empty results")
            return []
        return self.vector_store.search(query, top_k=top_k)

    def graph_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Run Neo4j entity-based graph traversal."""
        return self.graph_retriever.search(query, top_k=top_k)

    def hybrid_search(self, query: str, top_k: int = 15) -> List[Dict]:
        """
        Run vector + graph search in parallel (ThreadPool) and merge with RRF.
        Tags each result with retrieval_type: 'vector', 'graph', or 'hybrid'.
        """
        with ThreadPoolExecutor(max_workers=2) as executor:
            vec_future = executor.submit(self.vector_search, query, 20)
            graph_future = executor.submit(self.graph_search, query, 10)
            vec_results = vec_future.result()
            graph_results = graph_future.result()

        logger.info(f"Vector results: {len(vec_results)}, Graph results: {len(graph_results)}")

        # Build lookup by chunk_id
        chunk_map: Dict[str, Dict] = {}

        # Track rank in each list
        vec_ranks: Dict[str, int] = {}
        graph_ranks: Dict[str, int] = {}

        for rank, chunk in enumerate(vec_results, start=1):
            cid = chunk.get("chunk_id", f"vec_{rank}")
            chunk_map[cid] = chunk
            vec_ranks[cid] = rank

        for rank, chunk in enumerate(graph_results, start=1):
            cid = chunk.get("chunk_id", f"grp_{rank}")
            if cid not in chunk_map:
                chunk_map[cid] = chunk
            graph_ranks[cid] = rank

        # Compute RRF scores
        rrf_scores: Dict[str, float] = {}
        for cid in chunk_map:
            score = 0.0
            if cid in vec_ranks:
                score += _rrf_score(vec_ranks[cid])
            if cid in graph_ranks:
                score += _rrf_score(graph_ranks[cid])
            rrf_scores[cid] = score

        # Sort by RRF score
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

        final = []
        for cid in sorted_ids[:top_k]:
            chunk = dict(chunk_map[cid])
            chunk["rrf_score"] = round(rrf_scores[cid], 6)
            # Tag retrieval type
            in_vec = cid in vec_ranks
            in_grp = cid in graph_ranks
            if in_vec and in_grp:
                chunk["retrieval_type"] = "hybrid"
            elif in_vec:
                chunk["retrieval_type"] = "vector"
            else:
                chunk["retrieval_type"] = "graph"
            final.append(chunk)

        logger.info(f"Hybrid search: {len(final)} results returned")
        return final

    def pack_context(self, chunks: List[Dict], max_tokens: int = MAX_TOKENS) -> str:
        """
        Pack retrieved chunks into a single context string for LLM input.
        - Graph paths are placed first (higher precision)
        - Vector chunks follow
        - Stops at max_tokens (estimated as chars / 4)
        """
        # Sort: graph_path chunks first
        sorted_chunks = sorted(
            chunks,
            key=lambda c: (0 if c.get("chunk_type") == "graph_path" else 1),
        )

        parts = []
        total_chars = 0
        max_chars = max_tokens * 4

        for chunk in sorted_chunks:
            cid = chunk.get("chunk_id", "?")
            text = chunk.get("raw_text", "") or chunk.get("enriched_text", "")
            separator = f"--- SOURCE {cid} [{chunk.get('retrieval_type','?')}] ---\n{text}\n"
            if total_chars + len(separator) > max_chars:
                break
            parts.append(separator)
            total_chars += len(separator)

        return "\n".join(parts)
