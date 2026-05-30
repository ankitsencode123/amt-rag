"""
SP3 — Retrieval CLI Demo
==========================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project

    # Index chunks first:
    python sp3_retrieval/run_retrieval.py --index --chunks outputs/parsed_chunks.json

    # Then search:
    python sp3_retrieval/run_retrieval.py \\
        --query "Apple supply chain ESG risks in Asia" --top-k 5

REQUIREMENTS: pip install -r sp3_retrieval/requirements.txt
"""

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
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
logger = logging.getLogger("sp3.run_retrieval")


def index_chunks(chunks_path: str) -> None:
    from sp3_retrieval.vector_store import VectorStore

    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)
    logger.info(f"Loaded {len(chunks)} chunks for indexing")

    vs = VectorStore()
    vs.initialize()

    batch_size = 64
    with tqdm(total=len(chunks), desc="🔢 Embedding & indexing", unit="chunk") as pbar:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i: i + batch_size]
            vs.index_chunks(batch, batch_size=batch_size)
            pbar.update(len(batch))

    info = vs.get_collection_info()
    logger.info(f"Index ready: {info}")
    print(f"\n✅ Indexed {info.get('points_count', '?')} chunks into Qdrant")


def run_search(query: str, top_k: int = 5) -> None:
    from sp3_retrieval.hybrid_search import HybridSearchEngine

    engine = HybridSearchEngine()
    start = time.time()
    results = engine.hybrid_search(query, top_k=top_k)
    elapsed = (time.time() - start) * 1000

    print(f"\n🔍 Query: '{query}'")
    print(f"⏱  Retrieved {len(results)} results in {elapsed:.0f}ms\n")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r.get('retrieval_type','?').upper()} | "
              f"RRF={r.get('rrf_score', 0):.4f} | "
              f"File: {r.get('source_filename','?')}")
        text = r.get("raw_text", "")[:150]
        print(f"     {text}…")
        print()


def main():
    parser = argparse.ArgumentParser(description="SP3: Hybrid Retrieval Engine")
    parser.add_argument("--query", help="Query string to search")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index", action="store_true", help="Index chunks before searching")
    parser.add_argument("--chunks", default="outputs/parsed_chunks.json")
    args = parser.parse_args()

    if args.index:
        index_chunks(args.chunks)

    if args.query:
        run_search(args.query, top_k=args.top_k)
    elif not args.index:
        print("Usage: python run_retrieval.py --query '<your query>' [--index --chunks <path>]")


if __name__ == "__main__":
    main()
