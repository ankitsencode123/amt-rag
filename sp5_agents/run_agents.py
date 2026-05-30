"""
SP5 — LangGraph Workflow Assembly & CLI
=========================================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp5_agents/run_agents.py \\
        --query "Which tier-2 suppliers in electronics violate CSRD 2026?" \\
        --non-interactive   # skip HITL prompt (auto-approve)

WHAT IT DOES:
    Builds a LangGraph StateGraph:
      START → supervisor → router → [vector|graph|temporal|web]_retriever
           → reflection → router (loop) / synthesis → [human_review] → END

REQUIREMENTS: pip install -r sp5_agents/requirements.txt
"""

import sys
import json
import logging
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("sp5.run_agents")

try:
    from langgraph.graph import StateGraph, END, START
    from langgraph.checkpoint.memory import MemorySaver
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    logger.error("langgraph not installed — pip install langgraph")

from sp5_agents.state_schema import State
from sp5_agents.agent_nodes import (
    supervisor, router, reflection, synthesis, human_review,
    vector_retriever, graph_retriever, temporal_retriever, web_searcher,
)


def should_continue_or_synthesize(state: dict) -> str:
    """
    Conditional edge: after reflection, either route to next sub-query
    or go to synthesis when all sub-queries are processed.
    Also enforces max iteration limit.
    """
    idx = state.get("current_sub_query_idx", 0)
    sub_queries = state.get("sub_queries", [])
    iteration = state.get("iteration_count", 0)
    max_iter = 5

    if iteration >= max_iter:
        logger.warning(f"Max iterations ({max_iter}) reached — forcing synthesis")
        return "synthesis"

    if idx >= len(sub_queries):
        return "synthesis"

    return "router"


def should_human_review(state: dict) -> str:
    """Conditional edge from synthesis: HITL if needed, else END."""
    if state.get("requires_human_review", False):
        return "human_review"
    return END


def build_graph(non_interactive: bool = False) -> "StateGraph":
    """Build and compile the LangGraph StateGraph."""
    if not HAS_LANGGRAPH:
        raise ImportError("langgraph not installed")

    # Patch human_review for non-interactive mode
    if non_interactive:
        def _auto_approve(state):
            state["human_feedback"] = "approved (auto)"
            logger.info("Non-interactive: auto-approving HITL")
            return state
        hr_node = _auto_approve
    else:
        hr_node = human_review

    workflow = StateGraph(dict)

    # Add all nodes
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("router", router)
    workflow.add_node("vector_retriever", vector_retriever)
    workflow.add_node("graph_retriever", graph_retriever)
    workflow.add_node("temporal_retriever", temporal_retriever)
    workflow.add_node("web_searcher", web_searcher)
    workflow.add_node("reflection", reflection)
    workflow.add_node("synthesis", synthesis)
    workflow.add_node("human_review", hr_node)

    # Edges
    workflow.set_entry_point("supervisor")
    workflow.add_edge("supervisor", "router")

    # Router conditional edges → retriever nodes
    workflow.add_conditional_edges(
        "router",
        lambda state: state.get("_next_node", "synthesis"),
        {
            "vector_retriever": "vector_retriever",
            "graph_retriever": "graph_retriever",
            "temporal_retriever": "temporal_retriever",
            "web_searcher": "web_searcher",
            "synthesis": "synthesis",
        },
    )

    # All retrievers → reflection
    for retriever_node in ["vector_retriever", "graph_retriever", "temporal_retriever", "web_searcher"]:
        workflow.add_edge(retriever_node, "reflection")

    # Reflection → loop back or synthesize
    workflow.add_conditional_edges(
        "reflection",
        should_continue_or_synthesize,
        {"router": "router", "synthesis": "synthesis"},
    )

    # Synthesis → HITL or END
    workflow.add_conditional_edges(
        "synthesis",
        should_human_review,
        {"human_review": "human_review", END: END},
    )

    workflow.add_edge("human_review", END)

    # Add memory saver for persistence
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


def run_query(query: str, non_interactive: bool = False) -> dict:
    """Run a complete query through the multi-agent workflow."""
    logger.info("=" * 60)
    logger.info("SP5: MULTI-AGENT ORCHESTRATION WORKFLOW")
    logger.info("=" * 60)

    graph = build_graph(non_interactive=non_interactive)

    initial_state = {
        "original_query": query,
        "sub_queries": [],
        "current_sub_query_idx": 0,
        "retrieved_chunks": [],
        "current_chunks": [],
        "reflection_scores": {},
        "sub_answers": [],
        "final_answer": "",
        "citations": [],
        "agent_trace": [],
        "confidence_score": 0.0,
        "requires_human_review": False,
        "iteration_count": 0,
        "web_search_triggered": False,
        "human_feedback": None,
    }

    thread_config = {"configurable": {"thread_id": abs(hash(query)) % 100000}}

    start = time.time()
    final_state = graph.invoke(initial_state, config=thread_config)
    elapsed = time.time() - start

    logger.info(f"Workflow completed in {elapsed:.1f}s")
    return final_state


def main():
    parser = argparse.ArgumentParser(description="SP5: Multi-Agent ESG Query System")
    parser.add_argument("--query", default="What are the key ESG risks for Apple in 2025?")
    parser.add_argument(
        "--non-interactive", action="store_true",
        help="Auto-approve HITL (no stdin prompt)"
    )
    parser.add_argument("--trace-output", default="outputs/agent_trace.json")
    args = parser.parse_args()

    result = run_query(args.query, non_interactive=args.non_interactive)

    print("\n" + "=" * 70)
    print("🤖 FINAL ANSWER")
    print("=" * 70)
    print(result.get("final_answer", "No answer generated"))
    print(f"\n📊 Confidence: {result.get('confidence_score', 0):.3f}")
    print(f"🔗 Citations ({len(result.get('citations', []))}): {result.get('citations', [])[:5]}")
    print(f"🌐 Web search triggered: {result.get('web_search_triggered', False)}")
    print(f"👤 Human review: {result.get('requires_human_review', False)}")

    # Save trace
    Path(args.trace_output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.trace_output, "w") as f:
        json.dump(result.get("agent_trace", []), f, indent=2, default=str)
    print(f"\n📝 Agent trace saved → {args.trace_output}")


if __name__ == "__main__":
    main()
