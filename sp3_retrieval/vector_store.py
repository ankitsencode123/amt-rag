"""
SP3 — Vector Store Setup & Indexing
======================================
Uses Qdrant (local/in-memory mode) with sentence-transformers for embeddings.

HOW TO USE:
    from sp3_retrieval.vector_store import VectorStore
    vs = VectorStore()
    vs.index_chunks(chunks)
    results = vs.search("Apple supply chain ESG risks", top_k=10)
"""

import os
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp3.vector_store")

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct,
        HnswConfigDiff, OptimizersConfigDiff,
    )
    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False
    logger.error("qdrant-client not installed — pip install qdrant-client")

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False
    logger.error("sentence-transformers not installed")

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "esg_chunks")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # 384-dim, lightweight
EMBEDDING_DIM = 384
QDRANT_PATH = os.getenv("QDRANT_PATH", "data/qdrant_db")

_global_client = None


class VectorStore:
    """
    Qdrant-backed vector store with HNSW indexing and autocut filtering.
    Uses local persistence (on-disk) so embeddings survive restarts.
    """

    def __init__(self, collection_name: str = COLLECTION_NAME):
        self.collection_name = collection_name
        self.client: Optional[Any] = None
        self.model: Optional[Any] = None
        self._initialized = False

    def initialize(self) -> bool:
        """Set up Qdrant client and embedding model."""
        if not HAS_QDRANT or not HAS_ST:
            return False
            
        global _global_client
        
        try:
            if _global_client is not None:
                self.client = _global_client
                logger.debug("Using existing global Qdrant client")
            else:
                # Use local persistent storage
                Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=QDRANT_PATH)
                _global_client = self.client
                logger.info(f"Qdrant client initialized at {QDRANT_PATH}")
        except Exception as e:
            error_str = str(e).lower()
            if "validation error" in error_str or "unsupported" in error_str:
                logger.warning(f"On-disk Qdrant schema error ({e}) — deleting stale DB and retrying")
                import shutil
                try:
                    shutil.rmtree(QDRANT_PATH, ignore_errors=True)
                    Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
                    self.client = QdrantClient(path=QDRANT_PATH)
                    _global_client = self.client
                    logger.info(f"Qdrant re-initialized at {QDRANT_PATH} (re-indexing required)")
                except Exception as e2:
                    logger.warning(f"On-disk retry also failed ({e2}) — using in-memory mode")
                    self.client = QdrantClient(":memory:")
            else:
                logger.warning(f"On-disk Qdrant locked or failed ({e}) — using in-memory mode")
                self.client = QdrantClient(":memory:")

        try:
            self.model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info(f"Embedding model loaded: {EMBEDDING_MODEL}")
        except Exception as e:
            logger.error(f"Could not load embedding model: {e}")
            return False

        self._ensure_collection()
        self._initialized = True
        return True

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it doesn't exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM,
                    distance=Distance.COSINE,
                ),
                hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
            )
            logger.info(f"Created Qdrant collection '{self.collection_name}'")
        else:
            logger.info(f"Qdrant collection '{self.collection_name}' already exists")

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of strings using sentence-transformers."""
        return self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    def index_chunks(self, chunks: List[Dict], batch_size: int = 64) -> int:
        """
        Embed and upsert chunks into Qdrant.
        Returns number of points indexed.
        """
        if not self._initialized:
            if not self.initialize():
                return 0

        points = []
        total = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i: i + batch_size]
            texts = [c.get("enriched_text", c.get("raw_text", "")) for c in batch]
            # Filter empty texts
            valid_pairs = [(t, c) for t, c in zip(texts, batch) if t.strip()]
            if not valid_pairs:
                continue

            valid_texts, valid_chunks = zip(*valid_pairs)
            embeddings = self.embed(list(valid_texts))

            for emb, chunk in zip(embeddings, valid_chunks):
                # Build a serialisable payload (strip non-serialisable values)
                payload = {
                    k: v for k, v in chunk.items()
                    if isinstance(v, (str, int, float, bool, list, type(None)))
                }
                # Truncate large text fields to save Qdrant memory
                payload["raw_text"] = payload.get("raw_text", "")[:500]
                payload["enriched_text"] = payload.get("enriched_text", "")[:800]

                # Use a deterministic integer ID from chunk_id string
                chunk_id = chunk.get("chunk_id", "")
                point_id = abs(hash(chunk_id)) % (2**53)

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=emb.tolist(),
                        payload=payload,
                    )
                )

            # Upsert batch
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
            total += len(points)
            points = []
            logger.debug(f"Indexed batch {i//batch_size + 1} ({total} total)")

        logger.info(f"Indexed {total} chunks into Qdrant")
        return total

    def search(self, query: str, top_k: int = 20, ef_search: int = 100) -> List[Dict]:
        """
        Vector similarity search with autocut filtering.
        Autocut removes results below (mean_score - 1.5 * std_dev).
        """
        if not self._initialized:
            self.initialize()

        # Check collection has data
        try:
            info = self.client.get_collection(self.collection_name)
            pts = getattr(info, 'points_count', 0) or 0
            if pts == 0:
                logger.warning("Vector collection is empty — run with --index first")
                return []
        except Exception:
            pass

        query_vec = self.embed([query])[0].tolist()

        if hasattr(self.client, "query_points"):
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                limit=top_k,
            ).points
        else:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vec,
                limit=top_k,
            )

        if not results:
            return []

        scores = np.array([r.score for r in results])
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        threshold = mean_score - 1.5 * std_score

        filtered = []
        for r in results:
            if r.score >= threshold:
                payload = dict(r.payload or {})
                payload["relevance_score"] = round(r.score, 4)
                payload["retrieval_type"] = "vector"
                filtered.append(payload)

        logger.debug(f"Vector search: {len(results)} raw → {len(filtered)} after autocut (threshold={threshold:.3f})")
        return filtered

    def get_collection_info(self) -> Dict:
        """Return collection metadata."""
        if not self._initialized:
            return {}
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vectors_count": getattr(info, 'indexed_vectors_count', getattr(info, 'vectors_count', 0)),
            "points_count": getattr(info, 'points_count', 0),
            "status": str(info.status),
        }
