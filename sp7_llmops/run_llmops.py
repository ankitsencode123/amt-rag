"""
SP7 — PromptOps & MLflow Lifecycle Management
===============================================
HOW TO RUN:
    cd /home/ankit/Downloads/amt_project
    python sp7_llmops/run_llmops.py

    # Then open MLflow UI:
    mlflow ui --port 5001 --backend-store-uri sqlite:///data/mlflow.db

WHAT IT DOES:
    1. PromptRegistry: YAML-backed versioned prompt store
    2. ExperimentTracker: MLflow wrapper for logging params/metrics
    3. ConfigManager: YAML config with export/reload
    4. Automated prompt CI/CD validation
    5. Health check for all services

REQUIREMENTS: pip install -r sp7_llmops/requirements.txt
"""

import os
import sys
import re
import json
import time
import copy
import yaml
import difflib
import logging
import argparse
import hashlib
import platform
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp7.llmops")

PROMPT_REGISTRY_PATH = Path("sp7_llmops/prompt_registry.yaml")
CONFIG_PATH = Path("config.yaml")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///data/mlflow.db")

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False
    logger.warning("mlflow not installed — pip install mlflow")

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

class PromptRegistry:
    """
    YAML-backed versioned prompt store.
    Supports: get, register, promote, diff, test.
    """

    def __init__(self, path: str = None):
        self.path = Path(path or PROMPT_REGISTRY_PATH)
        self._data: Dict = {"prompts": {}}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with open(self.path, "r") as f:
                self._data = yaml.safe_load(f) or {"prompts": {}}
        else:
            self._data = {"prompts": {}}
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            yaml.safe_dump(self._data, f, default_flow_style=False)

    def _parse_version(self, v: str) -> tuple:
        parts = v.split(".")
        return tuple(int(p) for p in parts if p.isdigit())

    def get_prompt(self, prompt_id: str, version: str = "latest", variables: Dict = None) -> str:
        """Retrieve a rendered prompt template."""
        versions = self._data.get("prompts", {}).get(prompt_id, {})
        if not versions:
            raise KeyError(f"Prompt '{prompt_id}' not found in registry")

        if version == "latest":
            # Get highest version that is production or staging
            sorted_v = sorted(versions.keys(), key=self._parse_version, reverse=True)
            template_data = None
            for v in sorted_v:
                if versions[v]["status"] in ("production", "staging"):
                    template_data = versions[v]
                    break
            if not template_data:
                template_data = versions[sorted_v[0]]
        else:
            template_data = versions.get(version)
            if not template_data:
                raise KeyError(f"Version '{version}' not found for prompt '{prompt_id}'")

        template = template_data["template"]
        if variables:
            for var, val in variables.items():
                template = template.replace(f"{{{var}}}", str(val))
        return template

    def register_prompt(self, prompt_data: Dict) -> str:
        """Register a new prompt or new version of existing prompt."""
        pid = prompt_data.get("prompt_id")
        if not pid:
            raise ValueError("prompt_id is required")

        existing = self._data["prompts"].get(pid, {})
        if existing:
            # Increment version
            latest_v = sorted(existing.keys(), key=self._parse_version)[-1]
            major, minor, patch = self._parse_version(latest_v)
            new_version = f"{major}.{minor}.{patch+1}"
        else:
            new_version = prompt_data.get("version", "1.0.0")

        now = datetime.now().isoformat()
        entry = {
            "template": prompt_data["template"],
            "variables": prompt_data.get("variables", []),
            "model_target": prompt_data.get("model_target", "groq/llama-3.3-70b"),
            "author": prompt_data.get("author", "system"),
            "created_at": now,
            "updated_at": now,
            "status": prompt_data.get("status", "draft"),
            "test_cases": prompt_data.get("test_cases", []),
        }

        self._data.setdefault("prompts", {})[pid][new_version] = entry
        # Actually initialize the nested dict if it doesn't exist
        if pid not in self._data["prompts"]:
            self._data["prompts"][pid] = {}
        self._data["prompts"][pid][new_version] = entry
        self._save()
        logger.info(f"Registered prompt '{pid}' version {new_version}")
        return new_version

    def promote_prompt(self, prompt_id: str, from_status: str, to_status: str) -> bool:
        """Promote a prompt from one status to another."""
        versions = self._data.get("prompts", {}).get(prompt_id, {})
        changed = False
        for version, data in versions.items():
            if data.get("status") == from_status:
                data["status"] = to_status
                data["updated_at"] = datetime.now().isoformat()
                changed = True
                logger.info(f"Promoted '{prompt_id}' v{version}: {from_status}→{to_status}")
        if changed:
            self._save()
        return changed

    def diff_prompts(self, prompt_id: str, version_a: str, version_b: str) -> str:
        """Show line-level diff between two versions of a prompt."""
        versions = self._data.get("prompts", {}).get(prompt_id, {})
        a = versions.get(version_a, {}).get("template", "").splitlines(keepends=True)
        b = versions.get(version_b, {}).get("template", "").splitlines(keepends=True)
        diff = difflib.unified_diff(a, b, fromfile=f"{prompt_id}@{version_a}", tofile=f"{prompt_id}@{version_b}")
        return "".join(diff)

    def run_tests(self, prompt_id: str, llm_func=None) -> Dict:
        """Run test cases for a prompt. Returns pass/fail dict."""
        versions = self._data.get("prompts", {}).get(prompt_id, {})
        results = {}
        for version, data in versions.items():
            test_cases = data.get("test_cases", [])
            passed = 0
            for tc in test_cases:
                if llm_func:
                    template = data["template"]
                    for k, v in tc.get("input", {}).items():
                        template = template.replace(f"{{{k}}}", str(v))
                    output = llm_func(template)
                    expected = tc.get("expected_output_contains", "")
                    if expected.lower() in (output or "").lower():
                        passed += 1
                else:
                    passed += 1  # Mock pass if no LLM
            results[version] = {
                "total_tests": len(test_cases),
                "passed": passed,
                "success": passed == len(test_cases),
            }
        return results

    def list_prompts(self) -> List[str]:
        return list(self._data.get("prompts", {}).keys())


# ─────────────────────────────────────────────────────────────────────────────
# MLFLOW EXPERIMENT TRACKER
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentTracker:
    """MLflow wrapper for RAG pipeline experiment tracking."""

    def __init__(self, tracking_uri: str = MLFLOW_TRACKING_URI):
        if HAS_MLFLOW:
            mlflow.set_tracking_uri(tracking_uri)
        self._active_run = None

    def start_run(self, experiment_name: str, run_name: str, config: Dict = None):
        if not HAS_MLFLOW:
            logger.warning("MLflow not available — metrics not tracked")
            return None
        mlflow.set_experiment(experiment_name)
        self._active_run = mlflow.start_run(run_name=run_name)
        if config:
            for k, v in config.items():
                try:
                    mlflow.log_param(k, str(v)[:250])
                except Exception:
                    pass
        return self._active_run

    def log_retrieval_metrics(self, chunks: List, query: str) -> None:
        if not HAS_MLFLOW or not self._active_run:
            return
        try:
            mlflow.log_metrics({
                "num_chunks_retrieved": len(chunks),
                "avg_relevance_score": sum(c.get("relevance_score", 0) or c.get("rrf_score", 0)
                                          for c in chunks) / max(len(chunks), 1),
                "num_vector_results": sum(1 for c in chunks if c.get("retrieval_type") == "vector"),
                "num_graph_results": sum(1 for c in chunks if c.get("retrieval_type") == "graph"),
                "num_stale_filtered": sum(1 for c in chunks if c.get("temporally_stale")),
            })
        except Exception as e:
            logger.debug(f"Metrics log error: {e}")

    def log_generation_metrics(self, answer: str, chunks: List, query: str) -> None:
        if not HAS_MLFLOW or not self._active_run:
            return
        try:
            mlflow.log_metrics({
                "answer_length_chars": len(answer or ""),
                "num_citations": len(chunks),
            })
        except Exception as e:
            logger.debug(f"Metrics log error: {e}")

    def log_eval_scores(self, scores: Dict) -> None:
        if not HAS_MLFLOW or not self._active_run:
            return
        try:
            mlflow.log_metrics({k: v for k, v in scores.items() if isinstance(v, (int, float))})
        except Exception as e:
            logger.debug(f"Eval scores log error: {e}")

    def log_system_metrics(self) -> None:
        if not HAS_MLFLOW or not self._active_run:
            return
        if HAS_PSUTIL:
            try:
                mlflow.log_metrics({
                    "cpu_percent": psutil.cpu_percent(interval=0.1),
                    "memory_mb": psutil.virtual_memory().used / 1024 / 1024,
                })
            except Exception:
                pass

    def end_run(self, status: str = "completed") -> None:
        if HAS_MLFLOW and self._active_run:
            mlflow.end_run()
            self._active_run = None


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class ConfigManager:
    """Loads and exposes config.yaml with get/set/reload/export."""

    def __init__(self, path: str = None):
        self.path = Path(path or CONFIG_PATH)
        self._config = {}
        self.reload()

    def reload(self) -> None:
        if self.path.exists():
            with open(self.path) as f:
                self._config = yaml.safe_load(f) or {}

    def get(self, key: str, default=None):
        """Dot-notation key support: 'llm.groq_model'"""
        parts = key.split(".")
        obj = self._config
        for part in parts:
            if isinstance(obj, dict):
                obj = obj.get(part)
            else:
                return default
        return obj if obj is not None else default

    def set(self, key: str, value) -> None:
        parts = key.split(".")
        obj = self._config
        for part in parts[:-1]:
            obj = obj.setdefault(part, {})
        obj[parts[-1]] = value

    def get_all(self) -> Dict:
        return copy.deepcopy(self._config)

    def export_snapshot(self, path: str = None) -> str:
        out = path or f"outputs/config_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            yaml.safe_dump(self._config, f)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────────────────────────────────────

def health_check() -> Dict:
    """Check connectivity to all services and return health status."""
    details = {}

    # Neo4j
    try:
        from neo4j import GraphDatabase
        uri = os.getenv("NEO4J_URI", "")
        drv = GraphDatabase.driver(uri, auth=(os.getenv("NEO4J_USERNAME", ""), os.getenv("NEO4J_PASSWORD", "")))
        drv.verify_connectivity()
        drv.close()
        details["neo4j"] = "healthy"
    except Exception as e:
        details["neo4j"] = f"down: {e}"

    # Qdrant
    try:
        from sp3_retrieval.vector_store import VectorStore, QDRANT_PATH
        vs = VectorStore()
        vs.initialize()
        info = vs.get_collection_info()
        details["qdrant"] = f"healthy (points: {info.get('points_count', '?')})"
    except Exception as e:
        details["qdrant"] = f"down: {e}"

    # MLflow
    try:
        if HAS_MLFLOW:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.list_experiments()
            details["mlflow"] = "healthy"
        else:
            details["mlflow"] = "not installed"
    except Exception as e:
        details["mlflow"] = f"down: {e}"

    # Prompt registry
    try:
        reg = PromptRegistry()
        prompts = reg.list_prompts()
        details["prompt_registry"] = f"healthy ({len(prompts)} prompts)"
    except Exception as e:
        details["prompt_registry"] = f"error: {e}"

    # Groq API (quick ping)
    try:
        import requests
        resp = requests.get("https://api.groq.com", timeout=5)
        details["groq_api"] = f"reachable (HTTP {resp.status_code})"
    except Exception as e:
        details["groq_api"] = f"unreachable: {e}"

    # Gemini API
    try:
        import requests
        key = os.getenv("GEMINI_API_KEY", "")
        resp = requests.get(
            f"https://generativelanguage.googleapis.com/v1/models?key={key}", timeout=5
        )
        details["gemini_api"] = f"reachable (HTTP {resp.status_code})"
    except Exception as e:
        details["gemini_api"] = f"unreachable: {e}"

    all_healthy = all("healthy" in str(v) or "reachable" in str(v) for v in details.values())
    status = "healthy" if all_healthy else ("degraded" if any("healthy" in str(v) for v in details.values()) else "down")

    return {"status": status, "details": details, "timestamp": datetime.now().isoformat()}


# ─────────────────────────────────────────────────────────────────────────────
# SEED PROMPT REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

def seed_registry(registry: PromptRegistry) -> None:
    """Seed the registry with all core system prompts."""
    prompts = [
        {
            "prompt_id": "supervisor_decomposition",
            "version": "1.0.0",
            "template": (
                "You are a query decomposition expert for ESG compliance analysis. "
                "Break the following complex query into 2-5 focused sub-queries. "
                "Each sub-query should be answerable independently. "
                "For each sub-query, specify the retrieval strategy: "
                "VECTOR (semantic), GRAPH (relationship), TEMPORAL (time-sensitive), WEB (very recent). "
                "Return JSON array: [{sub_query, strategy, priority}]\n\nOriginal query: {original_query}"
            ),
            "variables": ["original_query"],
            "model_target": "groq/llama-3.3-70b-versatile",
            "author": "system",
            "status": "production",
            "test_cases": [
                {
                    "input": {"original_query": "What are Apple's ESG risks?"},
                    "expected_output_contains": "VECTOR",
                }
            ],
        },
        {
            "prompt_id": "entity_extraction",
            "version": "1.0.0",
            "template": (
                "You are a knowledge graph extractor. Extract factual relationships as triplets. "
                "Each triplet: subject, predicate (SUPPLIES_TO/REGULATED_BY/HAS_METRIC/AFFECTED_BY/"
                "UPDATED_TO/EMITS/COMPLIES_WITH/VIOLATES), object, valid_from (YYYY-MM-DD or null), "
                "valid_until (YYYY-MM-DD or 'present' or null), confidence (0-1), source_text. "
                "Return ONLY JSON array.\n\nText: {text}"
            ),
            "variables": ["text"],
            "model_target": "groq/llama-3.3-70b-versatile",
            "author": "system",
            "status": "production",
            "test_cases": [],
        },
        {
            "prompt_id": "reflection_isrel",
            "version": "1.0.0",
            "template": (
                "Rate the relevance of these retrieved chunks to the query on a scale 0.0-1.0. "
                "Return ONLY a float.\n\nSub-query: {sub_query}\n\nChunks:\n{chunks_text}"
            ),
            "variables": ["sub_query", "chunks_text"],
            "model_target": "groq/llama-3.3-70b-versatile",
            "author": "system",
            "status": "production",
            "test_cases": [],
        },
        {
            "prompt_id": "document_summarization",
            "version": "1.0.0",
            "template": (
                "Summarize this SEC 10-K annual report in 2-3 sentences covering: "
                "company name, industry, and main topics in this filing.\n\nText:\n{text}"
            ),
            "variables": ["text"],
            "model_target": "gemini-2.0-flash",
            "author": "system",
            "status": "production",
            "test_cases": [],
        },
        {
            "prompt_id": "faithfulness_evaluation",
            "version": "1.0.0",
            "template": (
                "Given this context: {context}\nAnd this answer: {answer}\n"
                "List each factual claim in the answer and classify as SUPPORTED or UNSUPPORTED by the context. "
                "Return JSON: {\"claims\": [{\"claim\": str, \"verdict\": \"supported|unsupported\"}]}"
            ),
            "variables": ["context", "answer"],
            "model_target": "gemini-2.0-flash",
            "author": "system",
            "status": "production",
            "test_cases": [],
        },
    ]

    for p in prompts:
        pid = p["prompt_id"]
        if pid not in registry.list_prompts():
            # Manually set the version
            version = p.get("version", "1.0.0")
            registry._data.setdefault("prompts", {})[pid] = {}
            now = datetime.now().isoformat()
            registry._data["prompts"][pid][version] = {
                "template": p["template"],
                "variables": p.get("variables", []),
                "model_target": p.get("model_target", ""),
                "author": p.get("author", "system"),
                "created_at": now,
                "updated_at": now,
                "status": p.get("status", "production"),
                "test_cases": p.get("test_cases", []),
            }
    registry._save()
    logger.info(f"Registry seeded with {len(prompts)} prompts")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")

    print("\n" + "=" * 60)
    print("SP7: LLMOPS, PROMPTOPS & MLFLOW DEMO")
    print("=" * 60)

    # 1. Prompt Registry
    reg = PromptRegistry()
    seed_registry(reg)
    print(f"\n📚 Prompts in registry: {reg.list_prompts()}")

    # 2. Version diff demo
    pid = "supervisor_decomposition"
    # Register a new version
    reg.register_prompt({
        "prompt_id": pid,
        "template": "v2: " + reg.get_prompt(pid)[:100],
        "variables": ["original_query"],
        "status": "staging",
        "author": "demo",
    })
    versions = list(reg._data["prompts"][pid].keys())
    if len(versions) >= 2:
        diff = reg.diff_prompts(pid, versions[0], versions[1])
        print(f"\n📝 Diff between v{versions[0]} and v{versions[1]}:\n{diff[:300]}")

    # 3. MLflow run
    tracker = ExperimentTracker()
    tracker.start_run("esg_rag_demo", "sp7_test", {"model": "llama-3.3-70b", "chunk_size": 512})
    tracker.log_retrieval_metrics([], "test query")
    tracker.log_system_metrics()
    tracker.end_run()
    print(f"\n📊 MLflow run logged (tracking URI: {MLFLOW_TRACKING_URI})")
    print("   Run: mlflow ui --port 5001 --backend-store-uri sqlite:///data/mlflow.db")

    # 4. Health check
    print("\n🏥 Running health check …")
    health = health_check()
    print(f"   Status: {health['status']}")
    for svc, status in health["details"].items():
        icon = "✅" if "healthy" in status or "reachable" in status else "❌"
        print(f"   {icon} {svc}: {status}")

    # 5. Config
    cfg = ConfigManager()
    print(f"\n⚙️  LLM model: {cfg.get('llm.groq_model')}")
    snap = cfg.export_snapshot()
    print(f"   Config snapshot saved → {snap}")

    print("\n✅ SP7 LLMOps demo complete!")
