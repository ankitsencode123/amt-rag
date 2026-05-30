"""
SP5 — State Schema for LangGraph Multi-Agent Workflow
=======================================================
Defines the TypedDict State shared across all agent nodes.
"""

from typing import TypedDict, List, Dict, Any, Optional


class State(TypedDict, total=False):
    """Shared state dictionary passed between all LangGraph nodes."""
    # Core query
    original_query: str
    supervisor_prompt: str

    # Decomposition results
    sub_queries: List[Dict]          # [{sub_query, strategy, priority}]
    current_sub_query_idx: int       # which sub_query we're working on

    # Retrieval
    retrieved_chunks: List[Dict]     # all chunks retrieved so far
    current_chunks: List[Dict]       # chunks for current sub-query

    # Reflection scores per sub-query text
    reflection_scores: Dict[str, Dict]  # {sub_query → {isrel, issup, isuse}}

    # Generated answers
    sub_answers: List[str]
    final_answer: str
    citations: List[str]             # chunk_ids used in final answer

    # Agent observability
    agent_trace: List[Dict]          # log of every agent step
    confidence_score: float
    requires_human_review: bool
    iteration_count: int
    web_search_triggered: bool

    # HITL
    human_feedback: Optional[str]
