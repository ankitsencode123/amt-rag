"""
SP5 — Agent Nodes (Supervisor, Router, Retrievers, Reflection, Synthesis, HITL)
==================================================================================
All LangGraph node functions for the multi-agent ESG compliance workflow.

Each node function takes a State dict and returns an updated State dict.
"""

import os
import re
import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp5.agent_nodes")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_SLEEP = 2.5

_groq_key_idx = 0


def _get_groq_key() -> str:
    keys = [k for k in [
        os.getenv("GROQ_API_KEY_1", ""),
        os.getenv("GROQ_API_KEY_2", ""),
    ] if k]
    if not keys:
        raise ValueError("No Groq API key set")
    return keys[_groq_key_idx % len(keys)]


def _call_groq(system: str, user: str, max_tokens: int = 1024, temperature: float = 0.1) -> Optional[str]:
    """Call Groq with retry and rate-limit handling."""
    global _groq_key_idx
    for attempt in range(3):
        try:
            resp = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {_get_groq_key()}", "Content-Type": "application/json"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user[:3000]},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                time.sleep(GROQ_SLEEP)
                return resp.json()["choices"][0]["message"]["content"]
            elif resp.status_code == 429:
                _groq_key_idx += 1
                wait = 5 * (2 ** attempt)
                logger.warning(f"Rate limited — sleeping {wait}s, rotating key")
                time.sleep(wait)
            else:
                logger.warning(f"Groq HTTP {resp.status_code}: {resp.text[:200]}")
                break
        except Exception as e:
            logger.error(f"Groq call error: {e}")
            time.sleep(2 ** attempt)
    return None


def _parse_json(text: str) -> Any:
    """Parse JSON from LLM response, handling markdown code fences."""
    text = re.sub(r"```(?:json)?", "", text or "").strip("` \n")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*?\]|\{.*?\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return None


def _log_trace(state: dict, node: str, details: str) -> None:
    """Append a step to the agent trace log."""
    state.setdefault("agent_trace", []).append({
        "timestamp": datetime.now().isoformat(),
        "node": node,
        "details": details,
        "iteration": state.get("iteration_count", 0),
    })


# ─────────────────────────────────────────────────────────────────────────────
# NODE 1: SUPERVISOR
# ─────────────────────────────────────────────────────────────────────────────

def supervisor(state: dict) -> dict:
    """
    Decompose the original query into 2-5 focused sub-queries.
    Each sub-query has: {sub_query, strategy, priority}
    """
    state.setdefault("iteration_count", 0)
    state["iteration_count"] = state["iteration_count"] + 1
    state.setdefault("sub_answers", [])
    state.setdefault("retrieved_chunks", [])
    state.setdefault("reflection_scores", {})
    state.setdefault("web_search_triggered", False)
    state.setdefault("citations", [])

    original_query = state.get("original_query", "")
    logger.info(f"Supervisor: decomposing query: '{original_query[:80]}…'")

    system = (
        "You are a query decomposition expert for ESG compliance analysis. "
        "Break the query into 2-5 focused sub-queries. "
        "For each, specify: sub_query (string), strategy (VECTOR|GRAPH|TEMPORAL|WEB), priority (1-5). "
        "Return ONLY a JSON array. No explanations."
    )
    response = _call_groq(system, f"Original query: {original_query}")
    sub_queries = _parse_json(response)

    if not sub_queries or not isinstance(sub_queries, list):
        # Fallback: single sub-query
        sub_queries = [
            {"sub_query": original_query, "strategy": "VECTOR", "priority": 1}
        ]
        logger.warning("Supervisor: fallback to single sub-query")

    # Ensure required fields
    for sq in sub_queries:
        sq.setdefault("strategy", "VECTOR")
        sq.setdefault("priority", 1)

    # Sort by priority (ascending = highest priority first)
    sub_queries.sort(key=lambda x: int(x.get("priority", 1)))

    state["sub_queries"] = sub_queries
    state.setdefault("current_sub_query_idx", 0)

    _log_trace(state, "supervisor",
               f"Decomposed into {len(sub_queries)} sub-queries: {[s['strategy'] for s in sub_queries]}")
    logger.info(f"Supervisor: {len(sub_queries)} sub-queries: {sub_queries}")
    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 2: ROUTER
# ─────────────────────────────────────────────────────────────────────────────

def router(state: dict) -> dict:
    """
    Route the current sub-query to the appropriate retriever node.
    Returns state updated with _next_node.
    """
    idx = state.get("current_sub_query_idx", 0)
    sub_queries = state.get("sub_queries", [])

    if idx >= len(sub_queries):
        state["_next_node"] = "synthesis"
        return state

    current = sub_queries[idx]
    strategy = current.get("strategy", "VECTOR").upper()
    state["_current_strategy"] = strategy

    route_map = {
        "VECTOR": "vector_retriever",
        "GRAPH": "graph_retriever",
        "TEMPORAL": "temporal_retriever",
        "WEB": "web_searcher",
    }
    target = route_map.get(strategy, "vector_retriever")
    _log_trace(state, "router", f"Sub-query #{idx+1} → {target}")
    logger.info(f"Router: sub-query #{idx+1} → {target}")
    state["_next_node"] = target
    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3a: VECTOR RETRIEVER
# ─────────────────────────────────────────────────────────────────────────────

def vector_retriever(state: dict) -> dict:
    """Retrieve chunks using hybrid vector + temporal search."""
    idx = state.get("current_sub_query_idx", 0)
    sub_query = state["sub_queries"][idx]["sub_query"]
    logger.info(f"VectorRetriever: '{sub_query[:60]}…'")

    try:
        from sp3_retrieval.hybrid_search import HybridSearchEngine
        from sp4_temporal.run_temporal import temporal_filter

        engine = HybridSearchEngine()
        chunks = engine.hybrid_search(sub_query, top_k=15)
        filtered = temporal_filter(sub_query, chunks)
        state.setdefault("retrieved_chunks", []).extend(filtered[:10])
        state["current_chunks"] = filtered[:10]
        _log_trace(state, "vector_retriever", f"Retrieved {len(filtered)} chunks")
    except Exception as e:
        logger.error(f"VectorRetriever error: {e}")
        state["current_chunks"] = []

    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3b: GRAPH RETRIEVER
# ─────────────────────────────────────────────────────────────────────────────

def graph_retriever(state: dict) -> dict:
    """Retrieve chunks via Neo4j entity traversal."""
    idx = state.get("current_sub_query_idx", 0)
    sub_query = state["sub_queries"][idx]["sub_query"]
    logger.info(f"GraphRetriever: '{sub_query[:60]}…'")

    try:
        from sp3_retrieval.graph_retriever import GraphRetriever
        from sp4_temporal.run_temporal import temporal_filter

        gr = GraphRetriever()
        chunks = gr.search(sub_query, top_k=10)
        filtered = temporal_filter(sub_query, chunks)
        state.setdefault("retrieved_chunks", []).extend(filtered)
        state["current_chunks"] = filtered
        gr.close()
        _log_trace(state, "graph_retriever", f"Graph retrieved {len(chunks)} paths")
    except Exception as e:
        logger.error(f"GraphRetriever error: {e}")
        state["current_chunks"] = []

    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3c: TEMPORAL RETRIEVER
# ─────────────────────────────────────────────────────────────────────────────

def temporal_retriever(state: dict) -> dict:
    """Retrieve with strict temporal focus (prefers vector + strong temporal filter)."""
    idx = state.get("current_sub_query_idx", 0)
    sub_query = state["sub_queries"][idx]["sub_query"]
    logger.info(f"TemporalRetriever: '{sub_query[:60]}…'")

    try:
        from sp3_retrieval.hybrid_search import HybridSearchEngine
        from sp4_temporal.run_temporal import temporal_filter

        engine = HybridSearchEngine()
        chunks = engine.vector_search(sub_query, top_k=20)
        filtered = temporal_filter(sub_query, chunks)
        # Only keep non-stale chunks
        non_stale = [c for c in filtered if not c.get("temporally_stale")]
        state.setdefault("retrieved_chunks", []).extend(non_stale[:10])
        state["current_chunks"] = non_stale[:10]
        _log_trace(state, "temporal_retriever", f"Non-stale chunks: {len(non_stale)}")
    except Exception as e:
        logger.error(f"TemporalRetriever error: {e}")
        state["current_chunks"] = []

    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3d: WEB SEARCHER (DuckDuckGo fallback)
# ─────────────────────────────────────────────────────────────────────────────

def web_searcher(state: dict) -> dict:
    """Search the web using DuckDuckGo (no API key needed)."""
    idx = state.get("current_sub_query_idx", 0)
    sub_query = state["sub_queries"][idx]["sub_query"]
    logger.info(f"WebSearcher: '{sub_query[:60]}…'")

    state["web_search_triggered"] = True
    web_chunks = []

    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(sub_query + " ESG compliance", max_results=5))
        for i, r in enumerate(results):
            web_chunks.append({
                "chunk_id": f"web_{abs(hash(r.get('href','')))}",
                "raw_text": f"{r.get('title','')} — {r.get('body', '')}",
                "enriched_text": r.get("body", ""),
                "source_filename": r.get("href", "web"),
                "element_type": "web_result",
                "retrieval_type": "web",
                "relevance_score": 0.6,
                "valid_from": "2025-01-01",
                "valid_until": "2026-12-31",
                "rrf_score": 0.5 - i * 0.05,
            })
    except Exception as e:
        logger.warning(f"DuckDuckGo search failed: {e}")
        web_chunks = [{
            "chunk_id": "web_fallback",
            "raw_text": f"Web search attempted for: {sub_query}. No results retrieved.",
            "enriched_text": "",
            "retrieval_type": "web",
            "relevance_score": 0.3,
            "valid_from": "2025-01-01",
            "valid_until": "2026-12-31",
        }]

    state.setdefault("retrieved_chunks", []).extend(web_chunks)
    state["current_chunks"] = web_chunks
    _log_trace(state, "web_searcher", f"Web search: {len(web_chunks)} results")
    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 4: REFLECTION (IsRel / IsSup / IsUse)
# ─────────────────────────────────────────────────────────────────────────────

def reflection(state: dict) -> dict:
    """
    Evaluate retrieved context quality and generate sub-answer.
    Implements CRAG reflection tokens: IsRel, IsSup, IsUse.
    """
    idx = state.get("current_sub_query_idx", 0)
    sub_queries = state.get("sub_queries", [])
    if idx >= len(sub_queries):
        return state

    current_sq = sub_queries[idx]
    sub_query = current_sq["sub_query"]
    chunks = state.get("current_chunks", [])

    chunks_text = "\n\n".join(
        c.get("raw_text", "")[:300] for c in chunks[:5]
    )[:2000]

    scores = {}

    # ── IsRel: relevance of retrieved chunks to sub-query ──
    isrel_response = _call_groq(
        "Rate the relevance of these retrieved chunks to the query on a scale 0.0-1.0. Return ONLY a float.",
        f"Sub-query: {sub_query}\n\nChunks:\n{chunks_text}",
        max_tokens=10,
    )
    try:
        scores["isrel"] = float(re.findall(r"\d+\.?\d*", isrel_response or "0.5")[0])
    except Exception:
        scores["isrel"] = 0.5

    # ── Generate sub-answer if IsRel is acceptable ──
    sub_answer = ""
    if scores["isrel"] >= 0.4 and chunks:
        sub_answer_resp = _call_groq(
            "You are an ESG compliance analyst. Answer the question using ONLY the provided context. "
            "Be concise and cite specific facts.",
            f"Context:\n{chunks_text}\n\nQuestion: {sub_query}",
            max_tokens=512,
        )
        sub_answer = sub_answer_resp or "Unable to generate answer from retrieved context."
    else:
        sub_answer = "Insufficient relevant context retrieved for this sub-query."

    # ── IsSup: what fraction of the sub-answer is supported? ──
    if sub_answer and chunks_text:
        issup_resp = _call_groq(
            "For each sentence in the answer, classify it as SUPPORTED or UNSUPPORTED by the context. "
            "Return JSON: {\"supported_ratio\": 0.0-1.0, \"unsupported_sentences\": []}",
            f"Context:\n{chunks_text}\n\nAnswer:\n{sub_answer}",
            max_tokens=300,
        )
        parsed = _parse_json(issup_resp)
        if parsed and isinstance(parsed, dict):
            scores["issup"] = float(parsed.get("supported_ratio", 0.7))
        else:
            scores["issup"] = 0.7
    else:
        scores["issup"] = 0.0

    # ── IsUse: is the answer actually useful? ──
    isuse_resp = _call_groq(
        "Is this answer useful and complete for the sub-query? Return ONLY a float 0.0-1.0.",
        f"Sub-query: {sub_query}\nAnswer: {sub_answer}",
        max_tokens=10,
    )
    try:
        scores["isuse"] = float(re.findall(r"\d+\.?\d*", isuse_resp or "0.6")[0])
    except Exception:
        scores["isuse"] = 0.6

    logger.info(f"Reflection scores for sub-query #{idx+1}: {scores}")

    # Store scores and sub-answer
    state.setdefault("reflection_scores", {})[sub_query] = scores
    state.setdefault("sub_answers", []).append(sub_answer)

    # Advance sub-query index
    state["current_sub_query_idx"] = idx + 1

    _log_trace(state, "reflection",
               f"Sub-query #{idx+1}: IsRel={scores['isrel']:.2f}, "
               f"IsSup={scores['issup']:.2f}, IsUse={scores['isuse']:.2f}")
    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 5: SYNTHESIS
# ─────────────────────────────────────────────────────────────────────────────

def synthesis(state: dict) -> dict:
    """Combine all sub-answers into a final coherent response with citations."""
    sub_answers = state.get("sub_answers", [])
    original_query = state.get("original_query", "")

    combined = "\n\n".join(
        f"[Sub-answer {i+1}]: {ans}"
        for i, ans in enumerate(sub_answers)
        if ans
    )

    final_resp = _call_groq(
        "You are an ESG compliance synthesis expert. Combine these sub-answers into a coherent, "
        "well-structured final answer. Include all key facts and highlight any risks or compliance issues. "
        "Do NOT add information not present in the sub-answers.",
        f"Original Question: {original_query}\n\nSub-answers:\n{combined}",
        max_tokens=1024,
        temperature=0.2,
    )
    final_answer = final_resp or combined or "Unable to synthesize a final answer."

    # Citations: collect all chunk_ids from retrieved chunks
    citations = list({
        c.get("chunk_id", "") for c in state.get("retrieved_chunks", [])
        if c.get("chunk_id")
    })

    # Confidence = mean of IsSup scores
    issup_scores = [
        v.get("issup", 0.5)
        for v in state.get("reflection_scores", {}).values()
    ]
    confidence = sum(issup_scores) / len(issup_scores) if issup_scores else 0.5

    # Determine if human review is needed
    requires_review = (
        confidence < 0.75
        or state.get("web_search_triggered", False)
        or state.get("iteration_count", 0) > 3
    )

    state["final_answer"] = final_answer
    state["citations"] = citations
    state["confidence_score"] = round(confidence, 3)
    state["requires_human_review"] = requires_review

    _log_trace(state, "synthesis",
               f"Final answer generated. Confidence={confidence:.2f}. "
               f"Citations: {len(citations)}. Review required: {requires_review}")
    logger.info(f"Synthesis complete. Confidence={confidence:.2f}, "
                f"requires_human_review={requires_review}")
    return state


# ─────────────────────────────────────────────────────────────────────────────
# NODE 6: HUMAN-IN-THE-LOOP
# ─────────────────────────────────────────────────────────────────────────────

def human_review(state: dict) -> dict:
    """
    Print the draft answer and wait for human APPROVE/REVISE/REJECT.
    In LangGraph interrupt() mode this would pause the graph.
    In standalone mode it reads from stdin.
    """
    print("\n" + "=" * 70)
    print("⚠️  HUMAN REVIEW REQUIRED")
    print("=" * 70)
    print(f"\n📋 Original Query:\n   {state.get('original_query', '')}\n")
    print(f"📊 Confidence Score: {state.get('confidence_score', 0):.3f}")
    print(f"🔗 Citations: {state.get('citations', [])[:5]}")
    print(f"\n📝 Draft Answer:\n{state.get('final_answer', '')[:600]}…")
    print("\n" + "-" * 70)
    print("Enter: APPROVE | REVISE <new instruction> | REJECT")

    try:
        user_input = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        user_input = "APPROVE"  # Non-interactive fallback

    if user_input.upper().startswith("APPROVE"):
        state["human_feedback"] = "approved"
    elif user_input.upper().startswith("REVISE"):
        instruction = user_input[6:].strip()
        state["human_feedback"] = f"revise:{instruction}"
        # Append revision instruction to final answer
        if instruction:
            state["final_answer"] = (
                state.get("final_answer", "") +
                f"\n\n[REVISION NOTE: {instruction}]"
            )
    elif user_input.upper().startswith("REJECT"):
        state["human_feedback"] = "rejected"
        state["final_answer"] = "[ANSWER REJECTED BY HUMAN REVIEWER]"
    else:
        state["human_feedback"] = "approved"

    _log_trace(state, "human_review", f"Human feedback: {state['human_feedback']}")
    return state
