"""
SP2 — Entity Normalizer
=========================
Deduplicates entity names using rapidfuzz fuzzy matching at 85% threshold.
Maintains a canonical_name → aliases lookup dict.

HOW TO USE:
    from sp2_knowledge_graph.entity_normalizer import EntityNormalizer
    norm = EntityNormalizer()
    canonical = norm.normalize("Apple Inc.")  # → "Apple"
"""

import json
import logging
from typing import Dict, List, Optional
from pathlib import Path

try:
    from rapidfuzz import process, fuzz
    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False
    import difflib

logger = logging.getLogger("sp2.entity_normalizer")

# Known canonical entity names (pre-seeded with our 10 tickers)
DEFAULT_CANONICALS = [
    "Apple", "Amazon", "Google", "Alphabet", "IBM", "Intel",
    "Meta", "Microsoft", "NVIDIA", "Oracle", "Tesla",
    "CSRD", "CSDDD", "ISSB", "IFRS", "SEC", "ESG",
    "European Union", "United States", "China", "India",
    "Scope 1", "Scope 2", "Scope 3",
]


class EntityNormalizer:
    """
    Maintains a canonical entity dictionary and normalises entity names using
    fuzzy matching (rapidfuzz) with a configurable similarity threshold.
    """

    def __init__(self, threshold: int = 85, seed_canonicals: Optional[List[str]] = None):
        self.threshold = threshold
        # canonical_name → list of alias strings
        self.canonical_to_aliases: Dict[str, List[str]] = {}
        # raw_name → canonical_name quick lookup cache
        self._cache: Dict[str, str] = {}

        seeds = seed_canonicals if seed_canonicals else DEFAULT_CANONICALS
        for name in seeds:
            self._add_canonical(name)

    def _add_canonical(self, name: str) -> None:
        clean = name.strip()
        if clean and clean not in self.canonical_to_aliases:
            self.canonical_to_aliases[clean] = []

    def _get_canonical_list(self) -> List[str]:
        return list(self.canonical_to_aliases.keys())

    def normalize(self, raw_name: str) -> str:
        """
        Return the canonical name for a given raw entity string.
        If no match above threshold, adds raw_name as a new canonical.
        """
        clean = raw_name.strip()
        if not clean:
            return clean

        if clean in self._cache:
            return self._cache[clean]

        canonicals = self._get_canonical_list()
        if not canonicals:
            self._add_canonical(clean)
            self._cache[clean] = clean
            return clean

        best_match = None
        best_score = 0

        if HAS_RAPIDFUZZ:
            result = process.extractOne(
                clean, canonicals, scorer=fuzz.WRatio, score_cutoff=self.threshold
            )
            if result:
                best_match, best_score, _ = result
        else:
            # Fallback: difflib
            matches = difflib.get_close_matches(clean, canonicals, n=1, cutoff=self.threshold / 100)
            if matches:
                best_match = matches[0]
                best_score = self.threshold

        if best_match:
            # Add raw_name as alias
            if clean not in self.canonical_to_aliases[best_match]:
                self.canonical_to_aliases[best_match].append(clean)
            self._cache[clean] = best_match
            return best_match
        else:
            # New entity — create canonical entry
            self._add_canonical(clean)
            self._cache[clean] = clean
            return clean

    def normalize_triplets(self, triplets: List[Dict]) -> List[Dict]:
        """Apply normalization to subject and object fields of all triplets."""
        for t in triplets:
            t["subject"] = self.normalize(t["subject"])
            t["object"] = self.normalize(t["object"])
        return triplets

    def get_alias_report(self) -> Dict:
        """Return summary of all canonical entities and their aliases."""
        return {
            "total_canonicals": len(self.canonical_to_aliases),
            "entities_with_aliases": {
                k: v for k, v in self.canonical_to_aliases.items() if v
            },
        }

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.canonical_to_aliases, f, indent=2)
        logger.info(f"Entity normalizer saved → {path}")

    def load(self, path: str) -> None:
        with open(path) as f:
            self.canonical_to_aliases = json.load(f)
        self._cache = {}
        logger.info(f"Entity normalizer loaded from {path}")
