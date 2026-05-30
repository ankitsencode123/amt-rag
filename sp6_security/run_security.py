"""
SP6 — PII Redaction & Zero-Trust Security Pipeline
=====================================================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp6_security/run_security.py

    # This will run the full pipeline on a test paragraph and show redaction results.

WHAT IT DOES:
    1. Regex layer: SSN, credit cards, email, phone, IP, passport
    2. NER layer: PERSON (hashed), LOCATION (redacted)
    3. Processor pipeline in order: attributes → regex → NER
    4. Audit log: JSONL with rotation at 10MB
    5. RBAC stub: role × sensitivity permission matrix

REQUIREMENTS: pip install -r sp6_security/requirements.txt
"""

import re
import sys
import json
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp6.security")

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

AUDIT_LOG_PATH = Path("logs/audit_log.jsonl")
AUDIT_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB

# ─────────────────────────────────────────────────────────────────────────────
# PII FIELDS that get hashed in chunk metadata (attributes processor)
# ─────────────────────────────────────────────────────────────────────────────
PII_METADATA_FIELDS = ["author", "reviewer", "contact_email", "auditor_name", "Customer Email",
                       "Customer Fname", "Customer Lname", "Customer Password"]

# RBAC permission matrix
RBAC_MATRIX = {
    "admin":   {"public": True, "confidential": True, "restricted": True},
    "manager": {"public": True, "confidential": True, "restricted": False},
    "analyst": {"public": True, "confidential": False, "restricted": False},
}

# ─────────────────────────────────────────────────────────────────────────────
# Layer 1: REGEX REDACTION
# ─────────────────────────────────────────────────────────────────────────────

REGEX_PATTERNS = [
    ("SSN",      r"\b\d{3}-\d{2}-\d{4}\b",                                 "[SSN_REDACTED]"),
    ("CC",       r"\b(?:\d{4}[-\s]?){3}\d{4}\b",                           "[CC_REDACTED]"),
    ("EMAIL",    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",   "[EMAIL_REDACTED]"),
    ("PHONE",    r"(\+?1?\s?)?(\(?\d{3}\)?[\s.\-]?)(\d{3}[\s.\-]?\d{4})", "[PHONE_REDACTED]"),
    ("IP",       r"\b(?:\d{1,3}\.){3}\d{1,3}\b",                           "[IP_REDACTED]"),
    ("PASSPORT", r"\b[A-Z]{1,2}\d{6,9}\b",                                 "[PASSPORT_REDACTED]"),
]


def regex_redact(text: str) -> Tuple[str, List[Dict]]:
    """
    Apply all regex patterns to text. Returns (redacted_text, list_of_events).
    """
    events = []
    for pii_type, pattern, replacement in REGEX_PATTERNS:
        def replace_fn(m):
            events.append({
                "type": pii_type,
                "position": m.start(),
                "replacement": replacement,
                "timestamp": datetime.now().isoformat(),
                "pipeline_stage": "regex",
            })
            return replacement
        text = re.sub(pattern, replace_fn, text)
    return text, events


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2: NER-BASED PII DETECTION
# ─────────────────────────────────────────────────────────────────────────────

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None and HAS_SPACY:
        for model in ["en_core_web_sm", "en_core_web_md"]:
            try:
                _nlp = spacy.load(model)
                break
            except Exception:
                pass
    return _nlp


def _hash6(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:6]


def ner_redact(text: str) -> Tuple[str, List[Dict]]:
    """
    Use spaCy NER to detect PERSON and city-level GPE entities.
    PERSON → [PERSON_<hash6>]  (preserves co-reference)
    GPE (city-level) → [LOCATION_REDACTED]
    """
    events = []
    nlp = _get_nlp()
    if not nlp:
        return text, events

    doc = nlp(text)
    replacements = []
    for ent in reversed(doc.ents):  # reversed to preserve character positions
        if ent.label_ == "PERSON":
            replacement = f"[PERSON_{_hash6(ent.text)}]"
            replacements.append((ent.start_char, ent.end_char, replacement))
            events.append({
                "type": "PERSON",
                "position": ent.start_char,
                "replacement": replacement,
                "timestamp": datetime.now().isoformat(),
                "pipeline_stage": "ner",
            })
        elif ent.label_ == "GPE":
            # Only redact city-level (short names, not countries)
            if len(ent.text.split()) <= 2 and len(ent.text) < 20:
                replacement = "[LOCATION_REDACTED]"
                replacements.append((ent.start_char, ent.end_char, replacement))
                events.append({
                    "type": "GPE",
                    "position": ent.start_char,
                    "replacement": replacement,
                    "timestamp": datetime.now().isoformat(),
                    "pipeline_stage": "ner",
                })

    # Apply replacements (in reverse order to preserve indices)
    for start, end, repl in sorted(replacements, key=lambda x: x[0], reverse=True):
        text = text[:start] + repl + text[end:]

    return text, events


# ─────────────────────────────────────────────────────────────────────────────
# Layer 3: PROCESSOR PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def redact_chunk(chunk: Dict) -> Dict:
    """
    Apply the ordered processor pipeline to a chunk dict:
    Step 1: Attributes processor (hash PII metadata fields)
    Step 2: Regex redaction on raw_text + enriched_text
    Step 3: NER redaction on the regex-cleaned output
    """
    all_events = []

    # ── STEP 1: Attributes processor ──
    for field in PII_METADATA_FIELDS:
        if field in chunk and chunk[field]:
            value = str(chunk[field])
            hashed = hashlib.sha256(value.encode()).hexdigest()[:12]
            all_events.append({
                "type": f"ATTRIBUTE:{field}",
                "position": -1,
                "replacement": hashed,
                "timestamp": datetime.now().isoformat(),
                "pipeline_stage": "attributes",
            })
            chunk[field] = hashed

    # ── STEP 2: Regex redaction ──
    for field in ["raw_text", "enriched_text"]:
        if chunk.get(field):
            cleaned, events = regex_redact(chunk[field])
            chunk[field] = cleaned
            all_events.extend(events)

    # ── STEP 3: NER redaction ──
    for field in ["raw_text", "enriched_text"]:
        if chunk.get(field):
            cleaned, events = ner_redact(chunk[field])
            chunk[field] = cleaned
            all_events.extend(events)

    chunk["pii_redacted"] = True
    chunk["redaction_count"] = len(all_events)
    chunk.setdefault("redaction_log", []).extend(all_events)
    return chunk


# ─────────────────────────────────────────────────────────────────────────────
# QUERY SANITIZER
# ─────────────────────────────────────────────────────────────────────────────

def sanitize_query(query: str, user_id: str = "anonymous") -> Dict:
    """Run the full redaction pipeline on a user query."""
    user_id_hash = hashlib.sha256(user_id.encode()).hexdigest()[:8]
    original_hash = hashlib.sha256(query.encode()).hexdigest()

    cleaned, regex_events = regex_redact(query)
    cleaned, ner_events = ner_redact(cleaned)
    all_events = regex_events + ner_events

    result = {
        "sanitized_query": cleaned,
        "original_hash": original_hash,
        "pii_found": len(all_events) > 0,
        "user_id_hash": user_id_hash,
    }

    if all_events:
        _write_audit_log([{
            **e,
            "user_id_hash": user_id_hash,
            "chunk_id": f"query_{original_hash[:8]}",
        } for e in all_events])

    return result


# ─────────────────────────────────────────────────────────────────────────────
# AUDIT LOG WRITER
# ─────────────────────────────────────────────────────────────────────────────

def _write_audit_log(events: List[Dict]) -> None:
    """Append events to JSONL audit log, rotating when it exceeds 10MB."""
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Check rotation
    if AUDIT_LOG_PATH.exists() and AUDIT_LOG_PATH.stat().st_size >= AUDIT_LOG_MAX_BYTES:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rotated = AUDIT_LOG_PATH.with_suffix(f".{ts}.jsonl")
        AUDIT_LOG_PATH.rename(rotated)
        logger.info(f"Audit log rotated → {rotated}")

    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event, default=str) + "\n")


def write_audit_log(events: List[Dict], log_path: str = None) -> None:
    """Public wrapper for writing audit log entries."""
    _write_audit_log(events)


# ─────────────────────────────────────────────────────────────────────────────
# RBAC STUB
# ─────────────────────────────────────────────────────────────────────────────

def check_rbac(user_role: str, chunk_sensitivity: str) -> bool:
    """
    Check whether user_role can access content of chunk_sensitivity level.
    Logs access denials to audit log.
    """
    role_perms = RBAC_MATRIX.get(user_role.lower(), {})
    allowed = role_perms.get(chunk_sensitivity.lower(), False)

    if not allowed:
        _write_audit_log([{
            "type": "ACCESS_DENIED",
            "user_role": user_role,
            "chunk_sensitivity": chunk_sensitivity,
            "timestamp": datetime.now().isoformat(),
            "pipeline_stage": "rbac",
            "position": -1,
            "replacement": "N/A",
        }])
        logger.warning(f"RBAC DENIED: role='{user_role}' cannot access sensitivity='{chunk_sensitivity}'")
    return allowed


# ─────────────────────────────────────────────────────────────────────────────
# CLI DEMO
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")

    test_text = (
        "The compliance report was filed by John Smith (SSN: 123-45-6789) "
        "on behalf of TechCorp. Contact: john.smith@techcorp.com or +1 (555) 123-4567. "
        "Server IP: 192.168.1.100. Passport: AB1234567. "
        "ESG score improved 15% in Q4 2024 for Southeast Asia operations."
    )

    print("\n📨 Original text:")
    print(test_text)

    # Regex redaction
    r1, ev1 = regex_redact(test_text)
    print(f"\n🔍 After regex redaction ({len(ev1)} events):")
    print(r1)

    # NER redaction
    r2, ev2 = ner_redact(r1)
    print(f"\n🧠 After NER redaction ({len(ev2)} events):")
    print(r2)

    # Full chunk pipeline
    test_chunk = {
        "chunk_id": "test_001", "raw_text": test_text, "enriched_text": test_text,
        "author": "John Smith", "element_type": "paragraph",
    }
    cleaned_chunk = redact_chunk(test_chunk)
    print(f"\n✅ Clean chunk raw_text: {cleaned_chunk['raw_text'][:200]}")
    print(f"   Redaction count: {cleaned_chunk['redaction_count']}")

    # Audit log
    write_audit_log(cleaned_chunk["redaction_log"])
    print(f"\n📋 Audit log written to: {AUDIT_LOG_PATH}")

    # RBAC test
    for role in ["analyst", "manager", "admin"]:
        for sens in ["public", "confidential", "restricted"]:
            ok = check_rbac(role, sens)
            print(f"   RBAC: {role:10s} → {sens:15s}: {'✅' if ok else '❌'}")

    print("\n✅ SP6 security pipeline test complete!")
