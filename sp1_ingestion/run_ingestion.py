"""
SP1 — Main Ingestion Runner
==============================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp1_ingestion/run_ingestion.py \\
        --input-dir /home/ankit/Desktop/sec_10k_html \\
        --output outputs/parsed_chunks.json \\
        --max-files 20 \\
        --no-gemini          # (optional) skip Gemini API calls for offline testing

WHAT IT DOES:
    1. Scans the input directory for HTML files (2 per ticker max)
    2. Parses each HTML file into structured chunks
    3. Applies PII redaction (via SP6 if available, else skipped)
    4. Optionally enriches with Gemini summaries
    5. Assigns chunk UUIDs and exports to parsed_chunks.json
    6. Shows a rich progress bar throughout

OUTPUT FILE: parsed_chunks.json
    - List of chunk dicts with all required fields for SP2, SP3, SP6
"""

import os
import sys
import uuid
import json
import time
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Optional

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("sp1.run_ingestion")


def select_html_files(input_dir: str, max_files: int, files_per_ticker: int = 2) -> List[str]:
    """
    Select HTML files to process — at most `files_per_ticker` per company ticker.
    Returns absolute paths sorted by ticker + file index.
    """
    html_dir = Path(input_dir)
    if not html_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Build a dict ticker → [sorted file paths]
    from collections import defaultdict
    ticker_files: Dict[str, List] = defaultdict(list)

    for f in sorted(html_dir.glob("*.html")):
        stem = f.stem  # e.g. AAPL_1
        parts = stem.split("_")
        if len(parts) >= 2:
            ticker = parts[0]
            idx_str = parts[1]
            if idx_str.isdigit():
                ticker_files[ticker].append((int(idx_str), f))

    selected = []
    for ticker in sorted(ticker_files.keys()):
        sorted_files = sorted(ticker_files[ticker], key=lambda x: x[0])
        for _, fpath in sorted_files[:files_per_ticker]:
            selected.append(str(fpath))
            if len(selected) >= max_files:
                return selected

    return selected


def finalize_chunk(raw_elem: Dict, order_idx: int) -> Dict:
    """
    Assign chunk_id (UUID) and ensure all required downstream fields are present.
    """
    chunk = dict(raw_elem)
    chunk.setdefault("chunk_id", str(uuid.uuid4()))
    chunk["reading_order_index"] = order_idx
    # Fields required by SP6
    chunk.setdefault("pii_redacted", False)
    chunk.setdefault("redaction_count", 0)
    chunk.setdefault("redaction_log", [])
    # Fields required by SP4 (will be updated by SP2 graph build)
    chunk.setdefault("valid_from", f"{chunk.get('filing_year', 2020)}-01-01")
    chunk.setdefault("valid_until", f"{chunk.get('filing_year', 2020)}-12-31")
    # Required by SP3
    chunk.setdefault("visual_description", "")
    chunk.setdefault("section_context", "")
    chunk.setdefault("document_context", "")
    chunk.setdefault("enriched_text", chunk.get("raw_text", ""))
    return chunk


def run_ingestion(
    input_dir: str,
    output_path: str,
    max_files: int = 20,
    files_per_ticker: int = 2,
    use_gemini: bool = True,
) -> List[Dict]:
    """
    Full SP1 pipeline: parse → classify → order → visual-process → embed → finalize.
    Returns the list of enriched chunk dicts.
    """
    from sp1_ingestion.html_parser import (
        pdf_reader,
        classify_elements,
        determine_reading_order,
        process_visual_elements,
    )
    from sp1_ingestion.contextual_embedder import generate_contextual_embeddings

    logger.info("=" * 60)
    logger.info("SP1: MULTIMODAL DOCUMENT INGESTION PIPELINE")
    logger.info("=" * 60)

    # Step 1: Select files
    logger.info("Step 1/5 — Selecting HTML files …")
    selected_files = select_html_files(input_dir, max_files, files_per_ticker)
    logger.info(f"Selected {len(selected_files)} files: {[Path(f).name for f in selected_files]}")

    all_chunks = []
    global_order = 0

    # Step 2-4: Parse + classify + order + visual
    logger.info("Step 2-4/5 — Parsing, classifying, ordering …")
    with tqdm(total=len(selected_files), desc="📄 Parsing HTML files", unit="file") as pbar:
        for fpath in selected_files:
            raw_elements = pdf_reader(fpath)
            classified = classify_elements(raw_elements)
            ordered = determine_reading_order(classified)
            processed = process_visual_elements(ordered)

            for elem in processed:
                chunk = finalize_chunk(elem, global_order)
                all_chunks.append(chunk)
                global_order += 1

            pbar.update(1)
            pbar.set_postfix({"total_chunks": global_order, "file": Path(fpath).name})

    logger.info(f"Total raw chunks after parsing: {len(all_chunks)}")

    # Step 5: Contextual embeddings (Gemini summaries)
    logger.info("Step 5/5 — Generating contextual embeddings via Gemini …")
    if use_gemini:
        with tqdm(desc="🧠 Gemini enrichment", total=len(all_chunks), unit="chunk") as pbar:
            # We call generate_contextual_embeddings which handles its own batching
            enriched = generate_contextual_embeddings(all_chunks, call_gemini=True)
            pbar.update(len(enriched))
    else:
        logger.info("Gemini enrichment skipped (--no-gemini flag)")
        for c in all_chunks:
            c["enriched_text"] = c["raw_text"]
            c["document_context"] = f"SEC 10-K filing ({c.get('ticker', '')})"
            c["section_context"] = "No section context (offline mode)"
        enriched = all_chunks

    # Export
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)

    logger.info(f"✅ Exported {len(enriched)} enriched chunks → {output_path}")

    # Summary stats
    type_counts = {}
    for c in enriched:
        t = c.get("element_type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    logger.info(f"Chunk types: {type_counts}")
    tickers = sorted({c.get("ticker", "?") for c in enriched})
    logger.info(f"Tickers covered: {tickers}")

    return enriched


def main():
    parser = argparse.ArgumentParser(
        description="SP1: SEC 10-K HTML Ingestion Pipeline"
    )
    parser.add_argument(
        "--input-dir",
        default=os.getenv("SEC_HTML_DIR", "/home/ankit/Desktop/sec_10k_html"),
        help="Directory containing HTML 10-K files",
    )
    parser.add_argument(
        "--output",
        default=os.getenv("OUTPUT_DIR", "outputs") + "/parsed_chunks.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--max-files", type=int, default=20, help="Max total HTML files to process"
    )
    parser.add_argument(
        "--files-per-ticker", type=int, default=2, help="Max files per company ticker"
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="Skip Gemini API calls (offline mode, faster)",
    )
    args = parser.parse_args()

    start = time.time()
    chunks = run_ingestion(
        input_dir=args.input_dir,
        output_path=args.output,
        max_files=args.max_files,
        files_per_ticker=args.files_per_ticker,
        use_gemini=not args.no_gemini,
    )
    elapsed = time.time() - start
    print(f"\n✅ Ingestion complete in {elapsed:.1f}s — {len(chunks)} chunks in '{args.output}'")


if __name__ == "__main__":
    main()
