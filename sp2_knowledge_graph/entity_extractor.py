"""
SP2 — Entity & Relation Extractor (Groq LLM)
================================================
Extracts (subject, predicate, object, timestamps, confidence) triplets
from text chunks using Groq's llama-3.3-70b model.

Respects Groq free-tier rate limits:
- Max 30 RPM → sleep 2.5s between calls
- Batches 5 chunks per LLM call to minimize API calls

HOW TO USE (called by run_graph_builder.py):
    from sp2_knowledge_graph.entity_extractor import extract_triplets_from_chunks
    triplets = extract_triplets_from_chunks(chunks)
"""

import os
import sys
import json
import time
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp2.entity_extractor")

# Groq config — rotate keys if rate-limited
GROQ_KEYS = [
    os.getenv("GROQ_API_KEY_1", ""),
    os.getenv("GROQ_API_KEY_2", ""),
]
_key_idx = 0

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_SLEEP = 2.5     # seconds between API calls to stay under 30 RPM
BATCH_SIZE = 5       # chunks per LLM call

SYSTEM_PROMPT = """You are a knowledge graph extractor for ESG and supply chain compliance documents.
Read the following text and extract ALL factual relationships as triplets in JSON format.

Each triplet must have:
- subject: entity name (company, regulation, supplier, region, product)
- predicate: one of [SUPPLIES_TO, REGULATED_BY, HAS_METRIC, AFFECTED_BY, UPDATED_TO, LOCATED_IN, EMITS, COMPLIES_WITH, VIOLATES, REPORTS, OPERATES_IN]
- object: target entity or value
- valid_from: date string YYYY-MM-DD if mentioned, else null
- valid_until: date string YYYY-MM-DD or "present" if mentioned, else null
- confidence: float 0.0-1.0
- source_text: exact sentence from which extracted

Output ONLY a JSON array. No explanations. No markdown. Just the JSON array.
If no relationships found, output: []"""


def _get_groq_key() -> str:
    global _key_idx
    keys = [k for k in GROQ_KEYS if k]
    if not keys:
        raise ValueError("No Groq API keys found in .env")
    key = keys[_key_idx % len(keys)]
    return key


def _rotate_key():
    global _key_idx
    _key_idx += 1


def _call_groq(text: str, max_retries: int = 3) -> Optional[str]:
    """Call Groq API with retry + key rotation on rate-limit."""
    for attempt in range(max_retries):
        api_key = _get_groq_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text[:3000]},  # cap to ~3K chars
            ],
            "temperature": 0.0,
            "max_tokens": 4096,
        }
        try:
            resp = requests.post(GROQ_URL, headers=headers, json=body, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            elif resp.status_code == 429:
                wait = 2 ** attempt * 5
                logger.warning(f"Groq rate-limited — rotating key, sleeping {wait}s")
                _rotate_key()
                time.sleep(wait)
            elif resp.status_code == 401:
                logger.error(f"Groq API key invalid — rotating")
                _rotate_key()
            else:
                logger.warning(f"Groq HTTP {resp.status_code}: {resp.text[:200]}")
                break
        except Exception as e:
            logger.error(f"Groq call error (attempt {attempt+1}): {e}")
            time.sleep(2 ** attempt)
    return None


def _recover_truncated_json(raw: str) -> List[Dict]:
    """Extract individual complete JSON objects from a possibly-truncated array.
    Uses brace-counting to find each top-level {...} object."""
    objects = []
    i = raw.find('[')
    if i == -1:
        i = 0
    i += 1  # skip past '['
    while i < len(raw):
        # skip whitespace and commas
        while i < len(raw) and raw[i] in ' ,\n\r\t':
            i += 1
        if i >= len(raw) or raw[i] == ']':
            break
        if raw[i] == '{':
            depth = 0
            start = i
            in_string = False
            escape_next = False
            for j in range(i, len(raw)):
                ch = raw[j]
                if escape_next:
                    escape_next = False
                    continue
                if ch == '\\':
                    escape_next = True
                    continue
                if ch == '"' and not escape_next:
                    in_string = not in_string
                    continue
                if in_string:
                    continue
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(raw[start:j+1])
                            objects.append(obj)
                        except json.JSONDecodeError:
                            pass
                        i = j + 1
                        break
            else:
                # Reached end of string without closing brace — truncated object
                break
        else:
            i += 1
    return objects


def _parse_triplets(raw: str, source_chunks: List[Dict]) -> List[Dict]:
    """Parse JSON array from Groq response, validate fields, attach metadata."""
    if not raw:
        return []
    # Strip markdown code fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip("` \n")

    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract first JSON array from the string
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except Exception:
                pass

    # Final fallback: recover individual objects from truncated JSON
    if data is None:
        recovered = _recover_truncated_json(raw)
        if recovered:
            logger.info(f"Recovered {len(recovered)} triplets from truncated JSON")
            data = recovered
        else:
            logger.warning(f"Could not parse triplets from Groq response: {raw[:200]}")
            return []

    if not isinstance(data, list):
        return []

    validated = []
    required = {"subject", "predicate", "object"}
    valid_predicates = {
        "SUPPLIES_TO", "REGULATED_BY", "HAS_METRIC", "AFFECTED_BY",
        "UPDATED_TO", "LOCATED_IN", "EMITS", "COMPLIES_WITH",
        "VIOLATES", "REPORTS", "OPERATES_IN",
    }

    for item in data:
        if not isinstance(item, dict):
            continue
        if not required.issubset(item.keys()):
            continue
        predicate = str(item.get("predicate", "")).upper().strip()
        if predicate not in valid_predicates:
            predicate = "AFFECTS"  # fallback

        # Attach source chunk IDs
        source_chunk_ids = [c["chunk_id"] for c in source_chunks]

        validated.append({
            "subject": str(item.get("subject", "")).strip(),
            "predicate": predicate,
            "object": str(item.get("object", "")).strip(),
            "valid_from": item.get("valid_from"),
            "valid_until": item.get("valid_until"),
            "confidence": float(item.get("confidence", 0.5)),
            "source_text": str(item.get("source_text", ""))[:400],
            "source_chunk_ids": source_chunk_ids,
        })

    return validated


def extract_triplets_from_chunks(
    chunks: List[Dict],
    batch_size: int = BATCH_SIZE,
) -> List[Dict]:
    """
    Extract triplets from a list of chunks by batching them and calling Groq.
    Returns a flat list of all extracted triplets.
    """
    all_triplets = []
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    logger.info(f"Extracting triplets from {len(chunks)} chunks in {total_batches} batches")

    for batch_i in range(0, len(chunks), batch_size):
        batch = chunks[batch_i: batch_i + batch_size]
        batch_num = batch_i // batch_size + 1

        # Combine batch text
        combined_text = "\n\n---\n\n".join(
            f"[{c.get('source_filename','?')} | {c.get('element_type','?')}]\n{c.get('raw_text','')[:500]}"
            for c in batch
        )

        logger.info(f"Batch {batch_num}/{total_batches} — {len(batch)} chunks")

        raw_response = _call_groq(combined_text)
        triplets = _parse_triplets(raw_response, batch)
        all_triplets.extend(triplets)

        logger.info(f"  → Extracted {len(triplets)} triplets")

        # Rate-limit sleep
        time.sleep(GROQ_SLEEP)

    logger.info(f"Total triplets extracted: {len(all_triplets)}")
    return all_triplets
