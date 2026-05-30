"""
SP2 — Graph Builder CLI
=========================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp2_knowledge_graph/run_graph_builder.py \\
        --chunks outputs/parsed_chunks.json \\
        --csv /home/ankit/Desktop/sec_10k_html/DataCoSupplyChainDataset.csv \\
        --max-rows 5000 \\
        --output outputs/graph_stats.json

WHAT IT DOES:
    1. Loads parsed chunks from SP1 output
    2. Extracts (subject, predicate, object, timestamps) triplets using Groq LLM
    3. Normalises entity names with rapidfuzz
    4. Inserts nodes + temporal edges into Neo4j Aura
    5. Loads supply chain CSV into Neo4j as Order/Product/Region subgraph
    6. Exports graph_stats.json with node/edge counts and date range

REQUIREMENTS: pip install -r sp2_knowledge_graph/requirements.txt
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("sp2.run_graph_builder")


def run_graph_builder(
    chunks_path: str,
    csv_path: str,
    output_path: str = "outputs/graph_stats.json",
    max_rows: int = 5000,
    chunk_limit: int = 200,
) -> dict:
    """
    Full SP2 pipeline: extract → normalize → insert → supply chain → stats.
    chunk_limit: max chunks to send to LLM (keep low to respect rate limits).
    """
    from sp2_knowledge_graph.entity_extractor import extract_triplets_from_chunks
    from sp2_knowledge_graph.entity_normalizer import EntityNormalizer
    from sp2_knowledge_graph.neo4j_inserter import Neo4jInserter
    from sp2_knowledge_graph.supply_chain_loader import load_supply_chain_csv

    logger.info("=" * 60)
    logger.info("SP2: TEMPORAL KNOWLEDGE GRAPH CONSTRUCTION")
    logger.info("=" * 60)

    # Step 1: Load chunks
    logger.info(f"Step 1/5 — Loading chunks from '{chunks_path}' …")
    if not Path(chunks_path).exists():
        logger.error(f"Chunks file not found: {chunks_path}")
        return {}
    with open(chunks_path, encoding="utf-8") as f:
        all_chunks = json.load(f)
    logger.info(f"Loaded {len(all_chunks)} chunks")

    # Limit to manageable size for rate limits
    chunks = all_chunks[:chunk_limit]
    logger.info(f"Using first {len(chunks)} chunks (limit={chunk_limit})")

    # Step 2: Extract triplets
    logger.info("Step 2/5 — Extracting triplets via Groq LLM …")
    # Filter to text-heavy chunks only (skip pure headings)
    text_chunks = [c for c in chunks if c.get("element_type") not in ("heading",) and len(c.get("raw_text", "")) > 50]
    logger.info(f"Processing {len(text_chunks)} text chunks")

    all_triplets = []
    batch_size = 5
    batches = [text_chunks[i:i+batch_size] for i in range(0, len(text_chunks), batch_size)]

    with tqdm(total=len(batches), desc="🔍 Extracting triplets", unit="batch") as pbar:
        for batch in batches:
            from sp2_knowledge_graph.entity_extractor import extract_triplets_from_chunks
            triplets = extract_triplets_from_chunks(batch, batch_size=len(batch))
            all_triplets.extend(triplets)
            pbar.update(1)
            pbar.set_postfix({"triplets": len(all_triplets)})

    logger.info(f"Total triplets extracted: {len(all_triplets)}")

    # Step 3: Normalize entities
    logger.info("Step 3/5 — Normalising entity names …")
    normalizer = EntityNormalizer()
    all_triplets = normalizer.normalize_triplets(all_triplets)
    normalizer.save("data/entity_normalizer.json")
    logger.info(f"Normalizer report: {normalizer.get_alias_report()['total_canonicals']} canonical entities")

    # Step 4: Insert into Neo4j
    logger.info("Step 4/5 — Inserting into Neo4j Aura …")
    graph_stats = {}
    with Neo4jInserter() as db:
        if db.driver:
            with tqdm(total=len(all_triplets), desc="📊 Neo4j insertion", unit="triplet") as pbar:
                results = {"success": 0, "failed": 0}
                with db.driver.session(database=db.database) as session:
                    for t in all_triplets:
                        ok = db.insert_triplet(session, t)
                        if ok:
                            results["success"] += 1
                        else:
                            results["failed"] += 1
                        pbar.update(1)
                logger.info(f"Triplet insertion: {results}")

            # Step 4b: Load supply chain CSV
            if csv_path and Path(csv_path).exists():
                logger.info("Step 4b — Loading supply chain CSV …")
                with tqdm(desc="📦 Supply chain CSV", total=max_rows, unit="rows") as pbar:
                    inserted = load_supply_chain_csv(db, csv_path, max_rows)
                    pbar.update(inserted)
            else:
                logger.warning(f"CSV not found at {csv_path} — skipping supply chain load")

            # Step 5: Graph stats
            logger.info("Step 5/5 — Collecting graph statistics …")
            graph_stats = db.get_graph_stats()
            graph_stats["triplets_extracted"] = len(all_triplets)
            graph_stats["triplets_inserted"] = results.get("success", 0)
            graph_stats["example_query_results"] = db.run_example_queries()
        else:
            logger.error("Could not connect to Neo4j — check .env credentials")

    # Save stats
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(graph_stats, f, indent=2, default=str)
    logger.info(f"✅ Graph stats saved → {output_path}")

    return graph_stats


def main():
    parser = argparse.ArgumentParser(description="SP2: Temporal Knowledge Graph Builder")
    parser.add_argument("--chunks", default="outputs/parsed_chunks.json")
    parser.add_argument(
        "--csv",
        default=os.getenv("SUPPLY_CHAIN_CSV",
                          "/home/ankit/Desktop/sec_10k_html/DataCoSupplyChainDataset.csv"),
    )
    parser.add_argument("--output", default="outputs/graph_stats.json")
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument(
        "--chunk-limit", type=int, default=200,
        help="Max chunks to send to LLM (reduce if hitting rate limits)",
    )
    args = parser.parse_args()

    start = time.time()
    stats = run_graph_builder(
        args.chunks, args.csv, args.output, args.max_rows, args.chunk_limit
    )
    elapsed = time.time() - start
    print(f"\n✅ Graph build complete in {elapsed:.1f}s")
    print(f"Node counts: {stats.get('node_counts', {})}")
    print(f"Edge counts: {stats.get('edge_counts', {})}")


if __name__ == "__main__":
    main()
