"""
SP4 — STAR-RAG Temporal Consistency Layer
==========================================
Ensures retrieved chunks are temporally valid for the query's time window.

HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp4_temporal/run_temporal.py \\
        --query "What are the CSRD requirements for 2026 reporting?"

HOW TO USE (library):
    from sp4_temporal.run_temporal import temporal_filter
    filtered_chunks = temporal_filter(query, chunks)

REQUIREMENTS: pip install -r sp4_temporal/requirements.txt
"""

import os
import sys
import json
import logging
import argparse
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp4.temporal")

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False

try:
    import dateparser
    from dateparser.search import search_dates
    HAS_DATEPARSER = True
except ImportError:
    HAS_DATEPARSER = False

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_START = "2025-01-01"
DEFAULT_END = "2026-12-31"
STALENESS_THRESHOLD = 0.1
PPR_ALPHA = 0.85
RULE_GRAPH_PATH = "data/rule_graph.json"
# ─────────────────────────────────────────────────────────────────────────────


def extract_query_time(query: str) -> Dict:
    """
    Extract temporal expressions from query and return date range dict.
    Falls back to DEFAULT_START/END if no date found.
    """
    raw_expressions = []
    start_date = DEFAULT_START
    end_date = DEFAULT_END
    confidence = 0.5

    # Pattern matching for common date expressions
    import re

    year_matches = re.findall(r"\b(20[12]\d)\b", query)
    quarter_matches = re.findall(r"\bQ([1-4])\s*(20[12]\d)\b", query)
    range_matches = re.findall(r"\b(20[12]\d)\s*[-–to]+\s*(20[12]\d)\b", query)
    relative = re.findall(
        r"\b(current|recent|now|today|this year|last year|next year)\b",
        query, re.IGNORECASE
    )

    current_year = datetime.now().year

    if range_matches:
        y1, y2 = range_matches[0]
        start_date = f"{y1}-01-01"
        end_date = f"{y2}-12-31"
        raw_expressions.append(f"{y1}-{y2}")
        confidence = 0.95
    elif quarter_matches:
        q, y = quarter_matches[0]
        q = int(q)
        month_start = (q - 1) * 3 + 1
        month_end = q * 3
        start_date = f"{y}-{month_start:02d}-01"
        end_date = f"{y}-{month_end:02d}-{'30' if month_end in (4,6,9,11) else '31'}"
        raw_expressions.append(f"Q{q} {y}")
        confidence = 0.9
    elif year_matches:
        y = year_matches[0]
        start_date = f"{y}-01-01"
        end_date = f"{y}-12-31"
        raw_expressions.append(y)
        confidence = 0.85
    elif relative:
        term = relative[0].lower()
        if "last" in term:
            y = current_year - 1
        elif "next" in term:
            y = current_year + 1
        else:
            y = current_year
        start_date = f"{y}-01-01"
        end_date = f"{y}-12-31"
        raw_expressions.append(term)
        confidence = 0.7
    else:
        # Try dateparser as a last resort
        if HAS_DATEPARSER:
            parsed = search_dates(query)
            if parsed:
                for _, dt in parsed:
                    start_date = dt.strftime("%Y-%m-%d")
                    raw_expressions.append(start_date)
                    confidence = 0.6
                    break

    return {
        "query_time_start": start_date,
        "query_time_end": end_date,
        "confidence": confidence,
        "raw_expressions_found": raw_expressions,
    }


def _quarter_label(d: date) -> str:
    """Convert a date to quarterly bucket label like 'Q1-2025'."""
    q = (d.month - 1) // 3 + 1
    return f"Q{q}-{d.year}"


def build_rule_graph(triplets: List[Dict]) -> "nx.DiGraph":
    """
    Construct a directed rule graph where:
    - Nodes = quarterly time buckets (Q1-2015 … Q4-2026)
    - Edges = recurring event patterns between quarters
    Returns an nx.DiGraph.
    """
    if not HAS_NX:
        logger.error("networkx not available")
        return None

    G = nx.DiGraph()

    # Create all quarterly nodes from 2015 to 2027
    start_y, end_y = 2015, 2027
    for y in range(start_y, end_y + 1):
        for q in range(1, 5):
            node = f"Q{q}-{y}"
            G.add_node(node, year=y, quarter=q)

    # Add sequential edges (Q1→Q2→Q3→Q4→Q1 next year)
    nodes = list(G.nodes())
    for i in range(len(nodes) - 1):
        G.add_edge(nodes[i], nodes[i + 1], weight=1.0, pattern="sequential")

    # Detect recurring patterns from triplets
    from collections import defaultdict
    predicate_quarter_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for t in triplets:
        pred = t.get("predicate", "")
        valid_from = t.get("valid_from")
        if valid_from and isinstance(valid_from, str) and len(valid_from) >= 7:
            try:
                d = datetime.strptime(valid_from[:7], "%Y-%m")
                bucket = _quarter_label(d.date())
                predicate_quarter_counts[pred][bucket] += 1
            except ValueError:
                pass

    # Add pattern edges for frequently recurring predicates
    for pred, quarter_counts in predicate_quarter_counts.items():
        sorted_q = sorted(quarter_counts.keys())
        for i in range(len(sorted_q) - 1):
            G.add_edge(
                sorted_q[i], sorted_q[i + 1],
                weight=quarter_counts[sorted_q[i]],
                pattern=pred,
            )

    # Save to disk
    data = nx.node_link_data(G)
    Path(RULE_GRAPH_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(RULE_GRAPH_PATH, "w") as f:
        json.dump(data, f)
    logger.info(f"Rule graph saved: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges → {RULE_GRAPH_PATH}")
    return G


def _load_rule_graph() -> Optional["nx.DiGraph"]:
    """Load rule graph from disk, or return None."""
    if not HAS_NX:
        return None
    try:
        with open(RULE_GRAPH_PATH) as f:
            data = json.load(f)
        return nx.node_link_graph(data)
    except Exception:
        return None


def run_ppr(rule_graph, query_time: Dict, alpha: float = PPR_ALPHA) -> Dict:
    """
    Personalized PageRank on the rule graph.
    Seed node = the query's time bucket.
    Returns dict[node_label → ppr_score].
    """
    if not rule_graph or not HAS_NX:
        return {}

    # Find seed node
    start_str = query_time.get("query_time_start", DEFAULT_START)
    try:
        seed_date = datetime.strptime(start_str[:10], "%Y-%m-%d").date()
    except ValueError:
        seed_date = date(2025, 1, 1)

    seed_node = _quarter_label(seed_date)

    if seed_node not in rule_graph:
        # Fall back to nearest node
        all_nodes = list(rule_graph.nodes())
        seed_node = all_nodes[len(all_nodes) // 2] if all_nodes else None

    if not seed_node:
        return {}

    personalization = {n: 0.0 for n in rule_graph.nodes()}
    personalization[seed_node] = 1.0

    try:
        ppr_scores = nx.pagerank(
            rule_graph,
            alpha=alpha,
            personalization=personalization,
            max_iter=100,
        )
    except Exception as e:
        logger.warning(f"PPR failed: {e}")
        ppr_scores = {seed_node: 1.0}

    return ppr_scores


def score_chunks_temporally(
    chunks: List[Dict],
    ppr_scores: Dict,
    query_time: Dict,
) -> List[Dict]:
    """
    Re-score chunks based on temporal overlap with the query window and PPR scores.
    Marks temporally stale chunks and re-sorts the list.
    """
    try:
        q_start = datetime.strptime(query_time["query_time_start"][:10], "%Y-%m-%d").date()
        q_end = datetime.strptime(query_time["query_time_end"][:10], "%Y-%m-%d").date()
    except (ValueError, KeyError):
        q_start, q_end = date(2025, 1, 1), date(2026, 12, 31)

    total_query_days = max((q_end - q_start).days, 1)

    for chunk in chunks:
        # Parse chunk validity dates
        try:
            c_start_str = str(chunk.get("valid_from", "2020-01-01"))[:10]
            c_start = datetime.strptime(c_start_str, "%Y-%m-%d").date()
        except ValueError:
            c_start = date(2020, 1, 1)

        try:
            c_end_str = str(chunk.get("valid_until", "2026-12-31"))[:10]
            c_end = datetime.strptime(c_end_str, "%Y-%m-%d").date()
        except ValueError:
            c_end = date(2026, 12, 31)

        # Overlap ratio
        overlap_start = max(c_start, q_start)
        overlap_end = min(c_end, q_end)
        overlap_days = max(0, (overlap_end - overlap_start).days)
        overlap_ratio = overlap_days / total_query_days

        # PPR score for chunk's time bucket
        mid_date = c_start + timedelta(days=(c_end - c_start).days // 2)
        bucket = _quarter_label(mid_date)
        ppr_score = ppr_scores.get(bucket, 0.1)

        # Combined temporal score
        temporal_score = 0.6 * overlap_ratio + 0.4 * ppr_score
        chunk["temporal_score"] = round(temporal_score, 4)
        chunk["temporally_stale"] = temporal_score < STALENESS_THRESHOLD
        chunk["chunk_time_bucket"] = bucket

    # Sort: non-stale first, then by combined relevance
    def sort_key(c):
        stale_penalty = 0 if not c.get("temporally_stale") else 1
        combined = c.get("rrf_score", c.get("relevance_score", 0.5)) * c.get("temporal_score", 0.5)
        return (stale_penalty, -combined)

    return sorted(chunks, key=sort_key)


def temporal_filter(query: str, chunks: List[Dict]) -> List[Dict]:
    """
    Full SP4 integration wrapper.
    1. Extract query time range
    2. Load (or build) rule graph
    3. Run PPR
    4. Score + re-rank chunks
    """
    query_time = extract_query_time(query)
    logger.info(f"Query time window: {query_time['query_time_start']} → {query_time['query_time_end']} "
                f"(confidence={query_time['confidence']:.2f})")

    rule_graph = _load_rule_graph()
    if rule_graph is None:
        logger.info("Rule graph not found — building from scratch")
        rule_graph = build_rule_graph([])  # Empty — just structural

    ppr_scores = run_ppr(rule_graph, query_time)
    scored_chunks = score_chunks_temporally(chunks, ppr_scores, query_time)

    stale_count = sum(1 for c in scored_chunks if c.get("temporally_stale"))
    logger.info(f"Temporal filter: {stale_count}/{len(scored_chunks)} chunks marked stale")

    return scored_chunks


if __name__ == "__main__":
    # CLI demo
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")

    parser = argparse.ArgumentParser(description="SP4: Temporal Consistency Layer")
    parser.add_argument("--query", default="What are CSRD requirements for 2026?")
    args = parser.parse_args()

    # Create fake chunks for demo
    fake_chunks = [
        {"chunk_id": f"c{i}", "raw_text": f"ESG content chunk {i}",
         "valid_from": f"{2018+i}-01-01", "valid_until": f"{2018+i}-12-31",
         "rrf_score": 0.8 - i * 0.05, "retrieval_type": "vector",
         "element_type": "paragraph"}
        for i in range(10)
    ]

    print(f"\nQuery: '{args.query}'")
    results = temporal_filter(args.query, fake_chunks)
    print("\n--- Temporally Ranked Chunks ---")
    for r in results:
        stale_marker = "⚠️ STALE" if r.get("temporally_stale") else "✅"
        print(f"  {stale_marker} chunk_id={r['chunk_id']} | "
              f"temporal_score={r.get('temporal_score', 0):.3f} | "
              f"bucket={r.get('chunk_time_bucket', '?')} | "
              f"valid: {r['valid_from']} → {r['valid_until']}")
