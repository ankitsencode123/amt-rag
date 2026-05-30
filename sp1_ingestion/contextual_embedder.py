"""
SP1 — Contextual Embedder
===========================
Generates document-level and section-level summaries using Gemini API,
then enriches each chunk with the summaries as 'enriched_text'.

HOW TO USE (called internally by run_ingestion.py):
    from sp1_ingestion.contextual_embedder import generate_contextual_embeddings
    enriched = generate_contextual_embeddings(chunks)
"""

import os
import sys
import json
import time
import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger("sp1.contextual_embedder")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
)

# Cache summaries so we don't re-call for the same document
_doc_summary_cache: Dict[str, str] = {}
_section_summary_cache: Dict[str, str] = {}


def _call_gemini(prompt: str, max_retries: int = 3) -> Optional[str]:
    """Call Gemini API with retry + exponential back-off."""
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 256, "temperature": 0.1},
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post(GEMINI_URL, headers=headers, json=body, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text", "").strip()
            elif resp.status_code == 429:
                wait = 2 ** attempt * 3
                logger.warning(f"Gemini rate-limited — sleeping {wait}s")
                time.sleep(wait)
            else:
                logger.warning(f"Gemini HTTP {resp.status_code}: {resp.text[:200]}")
                break
        except Exception as e:
            logger.error(f"Gemini call failed (attempt {attempt+1}): {e}")
            time.sleep(2 ** attempt)
    return None


def summarize_document(doc_id: str, chunks: List[Dict]) -> str:
    """Generate a 2-3 sentence document-level summary (cached by doc_id)."""
    if doc_id in _doc_summary_cache:
        return _doc_summary_cache[doc_id]

    # Take first 1500 chars of the document as context
    sample_text = " ".join(
        c["raw_text"] for c in chunks[:10] if c.get("element_type") != "table"
    )[:1500]

    prompt = (
        f"You are summarizing an SEC 10-K annual report. "
        f"Summarize this document in 2-3 sentences covering: company name, "
        f"industry, and the main topics covered in this filing.\n\nText:\n{sample_text}"
    )
    summary = _call_gemini(prompt)
    if not summary:
        # Fallback: use the first heading text as a minimal summary
        for c in chunks:
            if c.get("element_type") == "heading" and c.get("raw_text"):
                summary = f"SEC 10-K filing. Primary topic: {c['raw_text'][:100]}"
                break
        else:
            summary = "SEC 10-K annual report filing."

    _doc_summary_cache[doc_id] = summary
    logger.info(f"Document summary for {doc_id}: {summary[:80]}…")
    return summary


def summarize_section(section_key: str, section_chunks: List[Dict]) -> str:
    """Generate a 1-2 sentence section summary (cached by section_key hash)."""
    cache_key = hashlib.md5(section_key.encode()).hexdigest()
    if cache_key in _section_summary_cache:
        return _section_summary_cache[cache_key]

    sample = " ".join(
        c["raw_text"] for c in section_chunks[:5] if c["element_type"] != "table"
    )[:800]

    prompt = (
        f"Summarize this section of an SEC 10-K filing in 1-2 sentences. "
        f"What is this section about?\n\nSection content:\n{sample}"
    )
    summary = _call_gemini(prompt)
    if not summary:
        summary = f"Section covering: {section_key[:80]}"

    _section_summary_cache[cache_key] = summary
    return summary


def generate_contextual_embeddings(
    chunks: List[Dict],
    call_gemini: bool = True,
) -> List[Dict]:
    """
    Enrich each chunk with:
    - document_context: 2-3 sentence summary of the whole document
    - section_context: 1-2 sentence summary of the current section
    - enriched_text: '[Document Context: ...] [Section Context: ...] [Chunk: ...]'

    If call_gemini=False, uses deterministic fallbacks (for offline testing).
    """
    if not chunks:
        return chunks

    # Group chunks by document_id
    from collections import defaultdict
    doc_groups: Dict[str, List] = defaultdict(list)
    for c in chunks:
        doc_groups[c["document_id"]].append(c)

    enriched_all = []

    for doc_id, doc_chunks in doc_groups.items():
        logger.info(f"Enriching {len(doc_chunks)} chunks for document '{doc_id}'")

        # Document-level summary
        if call_gemini and GEMINI_API_KEY:
            doc_summary = summarize_document(doc_id, doc_chunks)
            time.sleep(1.0)  # rate limit courtesy sleep
        else:
            doc_summary = f"SEC 10-K filing for {doc_id}."

        # Identify sections by heading chunks
        current_section = "Introduction"
        section_chunks_buffer: List[Dict] = []
        section_assignments: List[str] = []

        for c in doc_chunks:
            if c["element_type"] == "heading":
                current_section = c["raw_text"][:80]
            section_assignments.append(current_section)

        # Group by section for section summaries
        section_groups: Dict[str, List] = defaultdict(list)
        for c, sec in zip(doc_chunks, section_assignments):
            section_groups[sec].append(c)

        section_summaries: Dict[str, str] = {}
        for sec_name, sec_chunks in section_groups.items():
            if call_gemini and GEMINI_API_KEY:
                sec_sum = summarize_section(f"{doc_id}::{sec_name}", sec_chunks)
                time.sleep(0.5)
            else:
                sec_sum = f"Content related to: {sec_name}"
            section_summaries[sec_name] = sec_sum

        # Attach enriched_text to each chunk
        for c, sec_name in zip(doc_chunks, section_assignments):
            sec_sum = section_summaries.get(sec_name, "")
            c["document_context"] = doc_summary
            c["section_context"] = sec_sum
            c["enriched_text"] = (
                f"[Document Context: {doc_summary}] "
                f"[Section Context: {sec_sum}] "
                f"[Chunk Content: {c['raw_text']}]"
            )
            enriched_all.append(c)

    return enriched_all
