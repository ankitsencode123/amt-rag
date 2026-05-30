"""
SP1 — HTML Parser for SEC 10-K Filings
===========================================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp1_ingestion/run_ingestion.py \\
        --input-dir /home/ankit/Desktop/sec_10k_html \\
        --output outputs/parsed_chunks.json \\
        --max-files 20

DESCRIPTION:
    Parses SEC 10-K HTML files into structured chunks with:
    - Element classification (heading/paragraph/table/list)
    - Sequential reading order (DOM order)
    - Unique chunk IDs, document metadata

REQUIREMENTS: pip install -r sp1_ingestion/requirements.txt
"""

import os
import sys
import uuid
import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup, Tag

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("sp1.html_parser")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
TABLE_TAGS = {"table"}
LIST_TAGS = {"ul", "ol"}
PARA_TAGS = {"p", "div", "span", "td", "th", "li"}


def extract_ticker_year(filename: str) -> tuple:
    """Extract ticker symbol and approximate year from filename like 'AAPL_1.html'."""
    stem = Path(filename).stem          # e.g. AAPL_1
    parts = stem.split("_")
    ticker = parts[0] if parts else "UNKNOWN"
    # file index 1–10 loosely maps to filing years 2015–2024
    idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
    year = 2014 + idx   # AAPL_1 → 2015, AAPL_10 → 2024
    return ticker, year


def classify_element(tag: Tag) -> str:
    """Classify a BeautifulSoup tag into one of the chunk types."""
    name = tag.name.lower() if tag.name else ""
    if name in HEADING_TAGS:
        return "heading"
    if name in TABLE_TAGS:
        return "table"
    if name in LIST_TAGS:
        return "list"
    # Check inline style for bold / large font → heading heuristic
    style = tag.get("style", "")
    if "font-weight:bold" in style.replace(" ", "") or "font-weight: bold" in style:
        text = tag.get_text(strip=True)
        if text and len(text) < 120:
            return "heading"
    return "paragraph"


def clean_text(text: str) -> str:
    """Normalise whitespace in extracted text."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_table_as_markdown(table_tag: Tag) -> str:
    """Convert an HTML table to a simple markdown-style text representation."""
    rows = []
    for tr in table_tag.find_all("tr"):
        cells = [clean_text(td.get_text()) for td in tr.find_all(["td", "th"])]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def pdf_reader(html_path: str) -> List[Dict[str, Any]]:
    """
    Parse a single SEC 10-K HTML file and return a list of raw element dicts.

    Each dict contains:
        tag_name, raw_text, element_type, page_number (always 0 for HTML),
        source_filename, ticker, filing_year
    """
    filepath = Path(html_path)
    ticker, year = extract_ticker_year(filepath.name)
    document_id = f"{ticker}_{year}"

    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except Exception as e:
        logger.error(f"Could not read {filepath}: {e}")
        return []

    try:
        soup = BeautifulSoup(content, "html.parser")
    except Exception as e:
        logger.error(f"Parse error on {filepath}: {e}")
        return []

    # Remove script / style / head noise
    for noise in soup(["script", "style", "head", "meta", "link", "noscript"]):
        noise.decompose()

    elements = []
    # Walk the DOM in order — HTML is already reading-order-correct
    for tag in soup.find_all(True):
        name = tag.name.lower() if tag.name else ""
        # Only extract leaf-level meaningful elements
        if name in HEADING_TAGS:
            text = clean_text(tag.get_text())
            if text:
                elements.append({
                    "tag_name": name, "raw_text": text,
                    "element_type": "heading",
                    "source_filename": filepath.name,
                    "document_id": document_id,
                    "ticker": ticker, "filing_year": year,
                    "page_number": 0,
                })
        elif name == "table":
            text = extract_table_as_markdown(tag)
            if text:
                elements.append({
                    "tag_name": name, "raw_text": text,
                    "element_type": "table",
                    "source_filename": filepath.name,
                    "document_id": document_id,
                    "ticker": ticker, "filing_year": year,
                    "page_number": 0,
                })
            # Don't recurse into table — already captured
            tag.decompose()
        elif name == "p":
            text = clean_text(tag.get_text())
            if text and len(text) > 20:  # skip trivial whitespace nodes
                elements.append({
                    "tag_name": name, "raw_text": text,
                    "element_type": classify_element(tag),
                    "source_filename": filepath.name,
                    "document_id": document_id,
                    "ticker": ticker, "filing_year": year,
                    "page_number": 0,
                })

    logger.info(f"Parsed '{filepath.name}': {len(elements)} elements (ticker={ticker}, year={year})")
    return elements


def classify_elements(raw_elements: List[Dict]) -> List[Dict]:
    """
    Assign/confirm element_type and attach reading_order_index.
    Input elements are already in DOM order so index = position in list.
    """
    for i, elem in enumerate(raw_elements):
        elem["reading_order_index"] = i
    return raw_elements


def determine_reading_order(classified: List[Dict]) -> List[Dict]:
    """
    Confirm DOM reading order is correct and chunk long paragraphs.
    Long paragraphs (> 512 words) are split into sub-chunks of ~256 words.
    """
    chunked = []
    MAX_WORDS = 300

    for elem in classified:
        words = elem["raw_text"].split()
        if len(words) <= MAX_WORDS or elem["element_type"] in ("table", "heading"):
            chunked.append(elem)
        else:
            # Split into sub-chunks
            for start in range(0, len(words), MAX_WORDS - 32):
                sub_words = words[start: start + MAX_WORDS]
                sub = dict(elem)
                sub["raw_text"] = " ".join(sub_words)
                sub["chunk_part"] = start // (MAX_WORDS - 32)
                chunked.append(sub)

    # Re-assign reading order after chunking
    for i, elem in enumerate(chunked):
        elem["reading_order_index"] = i
    return chunked


def process_visual_elements(elements: List[Dict]) -> List[Dict]:
    """
    HTML files don't contain image bytes — tables already extracted as text.
    This stub adds visual_description='N/A (HTML source — no image)' for tables.
    """
    for elem in elements:
        if elem["element_type"] == "table":
            elem["visual_description"] = (
                "Table extracted as text. Content: " + elem["raw_text"][:200]
            )
        else:
            elem["visual_description"] = ""
    return elements


def export_chunks_to_json(chunks: List[Dict], output_path: str) -> None:
    """Write the final chunk list to a JSON file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"Exported {len(chunks)} chunks → {output_path}")


if __name__ == "__main__":
    # Quick smoke-test
    test_file = "/home/ankit/Desktop/sec_10k_html/AAPL_1.html"
    if Path(test_file).exists():
        elems = pdf_reader(test_file)
        classified = classify_elements(elems)
        ordered = determine_reading_order(classified)
        final = process_visual_elements(ordered)
        export_chunks_to_json(final[:50], "/tmp/html_parser_test.json")
        print(f"✅ Smoke-test passed: {len(final)} chunks from {test_file}")
    else:
        print("⚠️  Test file not found — adjust path")
