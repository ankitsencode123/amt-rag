"""
SP3 — Graph Retriever
========================
Queries Neo4j for entity-centric multi-hop paths when entity names
are found in the query via spaCy NER.

HOW TO USE:
    from sp3_retrieval.graph_retriever import GraphRetriever
    gr = GraphRetriever()
    results = gr.search("Apple supply chain ESG risk in Asia")
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Optional

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp3.graph_retriever")

try:
    from neo4j import GraphDatabase
    HAS_NEO4J = True
except ImportError:
    HAS_NEO4J = False

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

# Known companies / regulations (fallback NER)
KNOWN_ENTITIES = [
    "Apple", "Amazon", "Google", "Alphabet", "IBM", "Intel",
    "Meta", "Microsoft", "NVIDIA", "Oracle", "Tesla",
    "CSRD", "CSDDD", "ISSB", "IFRS", "SEC", "GDPR",
    "Southeast Asia", "Asia", "Europe", "China", "India",
]


class GraphRetriever:
    """
    Extracts entity mentions from queries and runs 2-hop Neo4j traversals.
    Returns results as pseudo-chunk dicts (chunk_type='graph_path').
    """

    def __init__(self):
        self.driver = None
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        self._nlp = None
        self._connect()
        self._load_nlp()

    def _connect(self):
        if not HAS_NEO4J:
            return
        try:
            self.driver = GraphDatabase.driver(
                os.getenv("NEO4J_URI", ""),
                auth=(os.getenv("NEO4J_USERNAME", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
            )
            self.driver.verify_connectivity()
            logger.info("GraphRetriever connected to Neo4j")
        except Exception as e:
            logger.warning(f"GraphRetriever Neo4j connection failed: {e}")
            self.driver = None

    def _load_nlp(self):
        if not HAS_SPACY:
            return
        try:
            self._nlp = spacy.load("en_core_web_sm")
        except Exception:
            try:
                self._nlp = spacy.load("en_core_web_md")
            except Exception:
                logger.warning("spaCy model not available — using keyword matching")

    def _extract_entities(self, query: str) -> List[str]:
        """Extract entity names from query using spaCy NER + keyword fallback."""
        entities = []

        if self._nlp:
            doc = self._nlp(query)
            for ent in doc.ents:
                if ent.label_ in ("ORG", "GPE", "LAW", "PRODUCT", "PERSON"):
                    entities.append(ent.text)

        # Always add keyword matches
        for known in KNOWN_ENTITIES:
            if known.lower() in query.lower():
                entities.append(known)

        return list(set(entities))

    def _paths_to_chunks(self, paths: List[Dict]) -> List[Dict]:
        """Convert Neo4j path results to pseudo-chunk dicts."""
        seen = set()
        chunks = []
        for path in paths:
            text = path.get("description", "")
            if text and text not in seen:
                seen.add(text)
                # Extract dates from path for temporal filter compatibility
                valid_from = path.get("valid_from") or "2020-01-01"
                valid_until = path.get("valid_until") or "present"

                chunks.append({
                    "chunk_id": f"graph_{abs(hash(text))}",
                    "element_type": "graph_path",
                    "chunk_type": "graph_path",
                    "raw_text": text,
                    "enriched_text": text,
                    "retrieval_type": "graph",
                    "relevance_score": 0.75,
                    "valid_from": valid_from,
                    "valid_until": valid_until if valid_until != "present" else "2026-12-31",
                    "source_filename": "neo4j_graph",
                    "document_id": "knowledge_graph",
                })
        return chunks

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Extract entities from query and run 2-hop Neo4j traversal."""
        if not self.driver:
            logger.warning("No Neo4j connection — returning empty graph results")
            return []

        entities = self._extract_entities(query)
        if not entities:
            logger.debug("No entities found in query — skipping graph search")
            return []

        logger.info(f"Graph search entities: {entities}")
        all_paths = []

        with self.driver.session(database=self.database) as session:
            for entity in entities[:5]:  # cap at 5 entities per query
                try:
                    # 2-hop traversal
                    result = session.run(
                        """
                        MATCH (n)-[r1]->(m)-[r2]->(p)
                        WHERE toLower(n.name) CONTAINS toLower($name)
                        RETURN n.name AS subj, type(r1) AS pred1,
                               m.name AS mid, type(r2) AS pred2,
                               p.name AS obj,
                               r1.valid_from AS valid_from,
                               r1.valid_until AS valid_until
                        LIMIT 10
                        """,
                        name=entity,
                    )
                    for row in result:
                        path_text = (
                            f"{row['subj']} {row['pred1']} {row['mid']} "
                            f"→ {row['mid']} {row['pred2']} {row['obj']}"
                            f" (valid: {row['valid_from']} to {row['valid_until']})"
                        )
                        all_paths.append({
                            "description": path_text,
                            "valid_from": str(row["valid_from"] or "2020-01-01"),
                            "valid_until": str(row["valid_until"] or "2026-12-31"),
                        })

                    # Also try 1-hop as fallback
                    result1 = session.run(
                        """
                        MATCH (n)-[r]->(m)
                        WHERE toLower(n.name) CONTAINS toLower($name)
                        RETURN n.name AS subj, type(r) AS pred,
                               m.name AS obj,
                               r.valid_from AS valid_from,
                               r.valid_until AS valid_until
                        LIMIT 5
                        """,
                        name=entity,
                    )
                    for row in result1:
                        path_text = (
                            f"{row['subj']} {row['pred']} {row['obj']}"
                            f" (valid: {row['valid_from']} to {row['valid_until']})"
                        )
                        all_paths.append({
                            "description": path_text,
                            "valid_from": str(row["valid_from"] or "2020-01-01"),
                            "valid_until": str(row["valid_until"] or "2026-12-31"),
                        })

                except Exception as e:
                    logger.warning(f"Graph query error for entity '{entity}': {e}")

        chunks = self._paths_to_chunks(all_paths)
        return chunks[:top_k]

    def close(self):
        if self.driver:
            self.driver.close()
