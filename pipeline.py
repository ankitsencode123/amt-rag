"""
AMT-GraphRAG — Master Integration Pipeline
============================================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project

    # Full pipeline (ingest → graph → index → query → evaluate):
    python pipeline.py --query "What are Apple's key ESG risks in 2025?"

    # With gold answer for evaluation:
    python pipeline.py \\
        --query "What is CSRD and which companies does it apply to?" \\
        --gold-answer "CSRD is an EU ESG reporting directive for large companies."

    # Skip ingestion if already done:
    python pipeline.py --query "..." --skip-ingest --skip-graph

    # Full end-to-end from scratch:
    python pipeline.py --query "..." --ingest --graph --index

STEPS RUN:
    1. SP1: Ingest HTML files → parsed_chunks.json
    2. SP6: PII redaction on all chunks
    3. SP2: Build temporal knowledge graph in Neo4j
    4. SP3: Index chunks into Qdrant vector store
    5. SP7: Initialize PromptRegistry + MLflow run
    6. SP5: Run multi-agent query orchestration
    7. SP8: Evaluate answer + update Prometheus + drift detection
    8. SP7: Log all metrics to MLflow + end run

REQUIREMENTS: pip install -r requirements.txt
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Optional, Dict, List

from dotenv import load_dotenv
load_dotenv(".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pipeline.log"),
    ],
)
logger = logging.getLogger("pipeline")

# Ensure logs dir exists
Path("logs").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)


def step_1_ingest(
    input_dir: str,
    output_path: str = "outputs/parsed_chunks.json",
    max_files: int = 20,
    use_gemini: bool = True,
) -> List[Dict]:
    """SP1: Parse HTML files into structured chunks."""
    logger.info("━" * 60)
    logger.info("STEP 1/8: Document Ingestion (SP1)")
    logger.info("━" * 60)
    from sp1_ingestion.run_ingestion import run_ingestion
    return run_ingestion(
        input_dir=input_dir,
        output_path=output_path,
        max_files=max_files,
        use_gemini=use_gemini,
    )


def step_2_redact(chunks: List[Dict]) -> List[Dict]:
    """SP6: PII redaction on all chunks."""
    logger.info("━" * 60)
    logger.info("STEP 2/8: PII Redaction (SP6)")
    logger.info("━" * 60)
    from sp6_security.run_security import redact_chunk
    from tqdm import tqdm

    clean = []
    for chunk in tqdm(chunks, desc="🔒 PII Redaction", unit="chunk"):
        clean.append(redact_chunk(chunk))
    logger.info(f"Redaction complete: {len(clean)} chunks sanitized")
    return clean


def step_3_build_graph(
    chunks: List[Dict],
    csv_path: str,
    stats_path: str = "outputs/graph_stats.json",
    chunk_limit: int = 200,
) -> Dict:
    """SP2: Build temporal knowledge graph."""
    logger.info("━" * 60)
    logger.info("STEP 3/8: Knowledge Graph Construction (SP2)")
    logger.info("━" * 60)
    from sp2_knowledge_graph.entity_extractor import extract_triplets_from_chunks
    from sp2_knowledge_graph.entity_normalizer import EntityNormalizer
    from sp2_knowledge_graph.neo4j_inserter import Neo4jInserter
    from sp2_knowledge_graph.supply_chain_loader import load_supply_chain_csv
    from tqdm import tqdm

    text_chunks = [c for c in chunks[:chunk_limit]
                   if c.get("element_type") != "heading" and len(c.get("raw_text", "")) > 50]

    all_triplets = []
    batches = [text_chunks[i:i+5] for i in range(0, len(text_chunks), 5)]
    for batch in tqdm(batches, desc="🔍 Extracting triplets", unit="batch"):
        triplets = extract_triplets_from_chunks(batch, batch_size=len(batch))
        all_triplets.extend(triplets)

    normalizer = EntityNormalizer()
    all_triplets = normalizer.normalize_triplets(all_triplets)
    normalizer.save("data/entity_normalizer.json")

    stats = {}
    with Neo4jInserter() as db:
        if db.driver:
            with tqdm(total=len(all_triplets), desc="📊 Neo4j insert", unit="triplet") as pbar:
                with db.driver.session(database=db.database) as session:
                    for t in all_triplets:
                        db.insert_triplet(session, t)
                        pbar.update(1)

            if Path(csv_path).exists():
                load_supply_chain_csv(db, csv_path, max_rows=5000)

            stats = db.get_graph_stats()
            stats["triplets"] = len(all_triplets)

    Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)
    return stats


def step_4_index(chunks: List[Dict]) -> int:
    """SP3: Index chunks into Qdrant vector store."""
    logger.info("━" * 60)
    logger.info("STEP 4/8: Vector Store Indexing (SP3)")
    logger.info("━" * 60)
    from sp3_retrieval.vector_store import VectorStore
    from tqdm import tqdm

    vs = VectorStore()
    vs.initialize()
    total = 0
    batch_size = 64
    for i in tqdm(range(0, len(chunks), batch_size), desc="🔢 Indexing", unit="batch"):
        batch = chunks[i:i+batch_size]
        total += vs.index_chunks(batch, batch_size=batch_size)
    return total


def step_5_init_llmops():
    """SP7: Initialize PromptRegistry and MLflow."""
    logger.info("━" * 60)
    logger.info("STEP 5/8: LLMOps Initialization (SP7)")
    logger.info("━" * 60)
    from sp7_llmops.run_llmops import PromptRegistry, ExperimentTracker, ConfigManager, seed_registry

    registry = PromptRegistry()
    seed_registry(registry)
    tracker = ExperimentTracker()
    config = ConfigManager()
    return registry, tracker, config


def step_6_run_query(query: str, non_interactive: bool = True) -> Dict:
    """SP5: Run multi-agent orchestration workflow."""
    logger.info("━" * 60)
    logger.info("STEP 6/8: Agent Orchestration (SP5)")
    logger.info("━" * 60)

    # Sanitize query first (SP6)
    from sp6_security.run_security import sanitize_query
    sanitized = sanitize_query(query, user_id="pipeline_user")
    clean_query = sanitized["sanitized_query"]

    from sp5_agents.run_agents import run_query as agent_run
    return agent_run(clean_query, non_interactive=non_interactive)


def step_7_evaluate(result: Dict, gold_answer: Optional[str] = None) -> Dict:
    """SP8: Evaluate answer quality and update metrics."""
    logger.info("━" * 60)
    logger.info("STEP 7/8: Evaluation & Monitoring (SP8)")
    logger.info("━" * 60)
    from sp8_evaluation.run_evaluation import (
        RagasEvaluator, DriftDetector, instrument_rag_pipeline
    )

    metrics = instrument_rag_pipeline(port=8000)
    evaluator = RagasEvaluator()
    detector = DriftDetector()

    context = [c.get("raw_text", "") for c in result.get("retrieved_chunks", [])[:5]]
    scores = evaluator.run_full_evaluation(
        query=result.get("original_query", ""),
        answer=result.get("final_answer", ""),
        context_chunks=context,
        gold_answer=gold_answer,
    )

    # Update Prometheus
    if metrics:
        metrics["faithfulness"].set(scores["faithfulness"])
        metrics["context_relevance"].set(scores["context_relevance"])
        metrics["chunk_count"].set(len(result.get("retrieved_chunks", [])))
        if result.get("web_search_triggered"):
            metrics["web_search_count"].inc()
        if result.get("requires_human_review"):
            metrics["human_review_count"].inc()

    # Check for drift
    alerts = detector.update(scores)
    scores["drift_alerts"] = alerts

    return scores


def run_pipeline(
    query: str,
    gold_answer: Optional[str] = None,
    chunks_path: str = "outputs/parsed_chunks.json",
    csv_path: str = None,
    input_dir: str = None,
    do_ingest: bool = False,
    do_graph: bool = False,
    do_index: bool = False,
    use_gemini: bool = True,
    non_interactive: bool = True,
    chunk_limit: int = 200,
) -> Dict:
    """
    Full end-to-end pipeline: ingest → redact → graph → index → query → evaluate.
    """
    csv_path = csv_path or os.getenv("SUPPLY_CHAIN_CSV", "/home/ankit/Desktop/sec_10k_html/DataCoSupplyChainDataset.csv")
    input_dir = input_dir or os.getenv("SEC_HTML_DIR", "/home/ankit/Desktop/sec_10k_html")

    start_total = time.time()
    logger.info("=" * 60)
    logger.info("AMT-GraphRAG FULL PIPELINE START")
    logger.info(f"Query: {query}")
    logger.info("=" * 60)

    # Load or generate chunks
    chunks = []
    if do_ingest:
        chunks = step_1_ingest(input_dir, chunks_path, use_gemini=use_gemini)
        chunks = step_2_redact(chunks)
        # Save redacted chunks back
        with open(chunks_path, "w") as f:
            json.dump(chunks, f, indent=2)
    elif Path(chunks_path).exists():
        with open(chunks_path) as f:
            chunks = json.load(f)
        logger.info(f"Loaded {len(chunks)} existing chunks from {chunks_path}")
    else:
        logger.warning(f"No chunks file at {chunks_path} — run with --ingest first")

    # Build knowledge graph
    if do_graph and chunks:
        step_3_build_graph(chunks, csv_path, chunk_limit=chunk_limit)

    # Index into Qdrant
    if do_index and chunks:
        step_4_index(chunks)

    # Initialize LLMOps
    registry, tracker, config = step_5_init_llmops()

    # Start MLflow run
    tracker.start_run("esg_rag_pipeline", f"query_{int(time.time())}", config.get_all())

    # Run agent query
    result = step_6_run_query(query, non_interactive=non_interactive)
    tracker.log_retrieval_metrics(result.get("retrieved_chunks", []), query)
    tracker.log_generation_metrics(result.get("final_answer", ""), result.get("retrieved_chunks", []), query)

    # Evaluate
    eval_scores = step_7_evaluate(result, gold_answer)
    tracker.log_eval_scores(eval_scores)
    tracker.log_system_metrics()
    tracker.end_run()

    total_time = time.time() - start_total

    # Final output
    final_result = {
        "query": query,
        "final_answer": result.get("final_answer", ""),
        "citations": result.get("citations", []),
        "confidence_score": result.get("confidence_score", 0),
        "requires_human_review": result.get("requires_human_review", False),
        "evaluation": eval_scores,
        "agent_trace_length": len(result.get("agent_trace", [])),
        "total_time_seconds": round(total_time, 2),
    }

    # Save result
    out_path = "outputs/last_query_result.json"
    with open(out_path, "w") as f:
        json.dump(final_result, f, indent=2, default=str)

    logger.info("=" * 60)
    logger.info(f"✅ PIPELINE COMPLETE in {total_time:.1f}s")
    logger.info(f"   Confidence: {result.get('confidence_score', 0):.3f}")
    logger.info(f"   Faithfulness: {eval_scores.get('faithfulness', 0):.3f}")
    logger.info("=" * 60)

    return final_result


def main():
    parser = argparse.ArgumentParser(
        description="AMT-GraphRAG: Full ESG Compliance Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick query (uses existing parsed_chunks.json):
  python pipeline.py --query "What are Tesla's supply chain ESG risks?"

  # Full pipeline from scratch:
  python pipeline.py --query "..." --ingest --graph --index

  # With gold answer (enables correctness scoring):
  python pipeline.py --query "What is CSRD?" --gold-answer "CSRD is an EU ESG directive."
        """
    )
    parser.add_argument("--query", required=True, help="ESG compliance query to answer")
    parser.add_argument("--gold-answer", default=None, help="Gold standard answer for evaluation")
    parser.add_argument("--ingest", action="store_true", help="Run SP1 ingestion pipeline")
    parser.add_argument("--graph", action="store_true", help="Run SP2 graph construction")
    parser.add_argument("--index", action="store_true", help="Run SP3 vector indexing")
    parser.add_argument("--no-gemini", action="store_true", help="Skip Gemini API calls during ingestion")
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--chunks", default="outputs/parsed_chunks.json")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--chunk-limit", type=int, default=200)
    parser.add_argument("--interactive", action="store_true", help="Enable HITL human review prompts")
    args = parser.parse_args()

    result = run_pipeline(
        query=args.query,
        gold_answer=args.gold_answer,
        chunks_path=args.chunks,
        csv_path=args.csv,
        input_dir=args.input_dir,
        do_ingest=args.ingest,
        do_graph=args.graph,
        do_index=args.index,
        use_gemini=not args.no_gemini,
        non_interactive=not args.interactive,
        chunk_limit=args.chunk_limit,
    )

    print("\n" + "=" * 70)
    print("🤖 FINAL ANSWER:")
    print("=" * 70)
    print(result["final_answer"])
    print(f"\n📊 Confidence: {result['confidence_score']:.3f}")
    print(f"✅ Faithfulness: {result['evaluation'].get('faithfulness', 'N/A')}")
    print(f"📚 Citations: {len(result['citations'])}")
    print(f"⏱  Total time: {result['total_time_seconds']}s")
    print(f"\n📁 Full result saved → outputs/last_query_result.json")


if __name__ == "__main__":
    main()
