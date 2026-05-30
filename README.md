# 🕸️ AMT-GraphRAG
### Autonomous Multi-Agent Temporal GraphRAG for ESG Supply Chain Compliance

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1.x-green)](https://github.com/langchain-ai/langgraph)
[![Neo4j](https://img.shields.io/badge/Neo4j-Aura-purple)](https://neo4j.com/cloud/aura/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)](https://mlflow.org/)

---

## 📌 Overview

**AMT-GraphRAG** is an end-to-end **Graph-augmented Retrieval-Augmented Generation (GraphRAG)** pipeline built for **ESG (Environmental, Social & Governance) supply chain compliance and risk orchestration**.

It combines:
- 🧠 **LLM-powered entity extraction** (Groq llama-3.3-70b)
- 🕸️ **Temporal knowledge graphs** (Neo4j Aura)  
- 🔍 **Hybrid vector + graph retrieval** (Qdrant HNSW + RRF)
- 🤖 **Multi-agent orchestration** (LangGraph)
- 🔒 **PII redaction & RBAC security** (spaCy NER)
- 📊 **Full LLMOps & evaluation suite** (MLflow + Prometheus)

The system processes SEC 10-K regulatory filings and the DataCo Global Supply Chain dataset to answer complex ESG compliance queries like:
> *"Which tier-2 suppliers in electronics violate CSRD 2026 Scope 3 thresholds?"*

---

## 🏗️ Architecture

```
                         ┌─────────────────────────────────┐
                         │        pipeline.py               │
                         │   (End-to-End Orchestrator)      │
                         └──────┬──────────────────────┬───┘
                                │                      │
            ┌───────────────────▼───┐   ┌──────────────▼──────────────┐
            │   SP1: Ingestion      │   │   SP2: Knowledge Graph       │
            │  SEC 10-K HTML → JSON │──▶│  Groq NER → Neo4j Aura      │
            └───────────────────────┘   └──────────────┬──────────────┘
                                                        │
            ┌───────────────────────────────────────────▼──────────────┐
            │   SP3: Hybrid Retrieval                                   │
            │   Qdrant HNSW Vector Search + Neo4j Graph Traversal → RRF│
            └───────────────────────────────┬──────────────────────────┘
                                            │
            ┌───────────────────────────────▼──────────────────────────┐
            │   SP4: Temporal Consistency                               │
            │   STAR-RAG date scoring + PPR graph filter                │
            └───────────────────────────────┬──────────────────────────┘
                                            │
            ┌───────────────────────────────▼──────────────────────────┐
            │   SP5: Multi-Agent Orchestration (LangGraph)              │
            │   Planner → Retriever → Critic → Responder → HITL         │
            └────────┬──────────────────────┬───────────────────────────┘
                     │                      │
     ┌───────────────▼────┐   ┌─────────────▼────────────────────────┐
     │  SP6: Security     │   │  SP7: LLMOps + SP8: Evaluation        │
     │  PII Redact + RBAC │   │  MLflow · Prometheus · Gemini Judge   │
     └────────────────────┘   └───────────────────────────────────────┘
```

---

## 📁 Project Structure

```
amt-rag/
├── .env.example                 # ← Copy to .env and fill your API keys
├── config.yaml                  # System hyperparameters
├── requirements.txt             # Master dependencies
├── pipeline.py                  # 🔗 End-to-end pipeline entry point
│
├── sp1_ingestion/               # SP1: Document Ingestion & Embedding
│   ├── html_parser.py           #   Parse SEC 10-K HTML → structured chunks
│   ├── contextual_embedder.py   #   Gemini contextual summarization
│   └── run_ingestion.py         #   ← CLI entry point
│
├── sp2_knowledge_graph/         # SP2: Temporal Knowledge Graph
│   ├── entity_extractor.py      #   Groq LLM triplet extraction
│   ├── entity_normalizer.py     #   rapidfuzz entity deduplication
│   ├── neo4j_inserter.py        #   Neo4j Aura graph insertion
│   ├── supply_chain_loader.py   #   DataCo CSV → graph nodes
│   └── run_graph_builder.py     #   ← CLI entry point
│
├── sp3_retrieval/               # SP3: Hybrid Retrieval Engine
│   ├── vector_store.py          #   Qdrant HNSW dense indexing
│   ├── graph_retriever.py       #   Neo4j graph traversal
│   ├── hybrid_search.py         #   Reciprocal Rank Fusion (RRF) merge
│   └── run_retrieval.py         #   ← CLI entry point
│
├── sp4_temporal/                # SP4: Temporal Consistency Layer
│   └── run_temporal.py          #   STAR-RAG scoring + PPR graph filter
│
├── sp5_agents/                  # SP5: Multi-Agent Orchestration
│   ├── state_schema.py          #   LangGraph TypedDict state
│   ├── agent_nodes.py           #   Planner, Retriever, Critic, Responder
│   └── run_agents.py            #   ← CLI entry point
│
├── sp6_security/                # SP6: PII Redaction & Access Control
│   └── run_security.py          #   spaCy NER + RBAC pipeline
│
├── sp7_llmops/                  # SP7: LLMOps & Prompt Management
│   ├── prompt_registry.yaml     #   Versioned prompt registry
│   └── run_llmops.py            #   MLflow experiment tracking
│
├── sp8_evaluation/              # SP8: Evaluation & Monitoring
│   ├── gold_standard.json       #   Reference Q&A pairs for scoring
│   ├── generate_evaluation_report.py
│   └── run_evaluation.py        #   ← CLI entry point (Gemini-as-Judge)
│
├── data/                        # Runtime data (gitignored except metadata)
│   ├── entity_normalizer.json   #   Entity alias mapping
│   ├── rule_graph.json          #   STAR-RAG temporal rule graph
│   └── drift_history.json       #   Concept drift tracking history
│
├── outputs/                     # Generated outputs (mostly gitignored)
│   ├── evaluation_report.md     #   Sample evaluation report
│   ├── graph_stats.json         #   Knowledge graph build statistics
│   └── grafana_dashboard.json   #   Grafana monitoring dashboard config
│
└── logs/                        # Runtime logs (gitignored)
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/ankitsencode123/amt-rag.git
cd amt-rag

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure Environment

```bash
cp .env.example .env
# Open .env and fill in your API keys (Groq, Gemini, Neo4j)
```

> **Get your free API keys:**
> - Groq: https://console.groq.com/keys
> - Gemini: https://aistudio.google.com/app/apikey
> - Neo4j Aura (free tier): https://neo4j.com/cloud/aura/

### 3. Prepare Dataset

Download and place in a local directory (set paths in `.env`):
- **SEC 10-K HTML files** — `*.html` files named `TICKER_N.html` (e.g. `AAPL_1.html`)
- **DataCo Supply Chain CSV** — `DataCoSupplyChainDataset.csv`

---

## 🏃 Running the Pipeline

### Full End-to-End (First Run)

```bash
# Ingest documents, build graph, index vectors, then query:
python pipeline.py \
    --query "What are Apple's key ESG risks in 2025?" \
    --ingest --graph --index
```

### Subsequent Runs (data cached)

```bash
python pipeline.py \
    --query "Which suppliers are at risk under CSDDD by 2026?"
```

### With Gold Answer (enables correctness scoring)

```bash
python pipeline.py \
    --query "What is the CSRD regulation?" \
    --gold-answer "CSRD is the EU Corporate Sustainability Reporting Directive."
```

### Fast Mode (skip Gemini API calls)

```bash
python pipeline.py --query "..." --ingest --no-gemini
```

### Interactive Human-in-the-Loop Review

```bash
python pipeline.py --query "..." --interactive
```

---

## 🔬 Running Individual Subproblems

<details>
<summary><b>SP1 — Document Ingestion</b></summary>

```bash
# Parse 20 HTML files (2 per company ticker) with Gemini enrichment:
python sp1_ingestion/run_ingestion.py \
    --input-dir /path/to/sec_10k_html \
    --output outputs/parsed_chunks.json \
    --max-files 20 \
    --files-per-ticker 2

# Offline mode (no Gemini API calls):
python sp1_ingestion/run_ingestion.py \
    --input-dir /path/to/sec_10k_html \
    --output outputs/parsed_chunks.json \
    --no-gemini
```
**Output:** `outputs/parsed_chunks.json` — list of enriched document chunks
</details>

<details>
<summary><b>SP2 — Knowledge Graph Construction</b></summary>

```bash
# Requires: outputs/parsed_chunks.json from SP1
python sp2_knowledge_graph/run_graph_builder.py \
    --chunks outputs/parsed_chunks.json \
    --csv /path/to/DataCoSupplyChainDataset.csv \
    --max-rows 5000 \
    --chunk-limit 200
```
**Output:** `outputs/graph_stats.json`, Neo4j graph populated
</details>

<details>
<summary><b>SP3 — Hybrid Retrieval Engine</b></summary>

```bash
# Step 1: Index chunks (run once after SP1):
python sp3_retrieval/run_retrieval.py \
    --index \
    --chunks outputs/parsed_chunks.json

# Step 2: Run a search query:
python sp3_retrieval/run_retrieval.py \
    --query "Apple supply chain ESG risks in Southeast Asia" \
    --top-k 5
```
</details>

<details>
<summary><b>SP4 — Temporal Consistency Layer</b></summary>

```bash
python sp4_temporal/run_temporal.py \
    --query "What are the CSRD requirements for 2026 reporting?"
```
</details>

<details>
<summary><b>SP5 — Multi-Agent Orchestration</b></summary>

```bash
# Interactive mode (HITL human review enabled):
python sp5_agents/run_agents.py \
    --query "Which tier-2 suppliers in electronics violate CSRD 2026 Scope 3 thresholds?"

# Non-interactive (auto-approve HITL):
python sp5_agents/run_agents.py \
    --query "What are Apple's ESG risks?" \
    --non-interactive
```
Agent trace saved to: `outputs/agent_trace.json`
</details>

<details>
<summary><b>SP6 — PII Redaction & Security</b></summary>

```bash
python sp6_security/run_security.py
# Audit log written to: logs/audit_log.jsonl
```
</details>

<details>
<summary><b>SP7 — LLMOps & Prompt Management</b></summary>

```bash
python sp7_llmops/run_llmops.py

# View MLflow experiment dashboard:
mlflow ui --port 5001 --backend-store-uri sqlite:///data/mlflow.db
# Open: http://localhost:5001
```
</details>

<details>
<summary><b>SP8 — Evaluation & Monitoring</b></summary>

```bash
python sp8_evaluation/run_evaluation.py

# Check Prometheus metrics endpoint:
curl http://localhost:8000/metrics
```
</details>

---

## 📊 Monitoring Dashboards

| Tool | URL | How to Start |
|------|-----|-------------|
| **MLflow** | http://localhost:5001 | `mlflow ui --port 5001 --backend-store-uri sqlite:///data/mlflow.db` |
| **Prometheus** | http://localhost:8000/metrics | Auto-started by SP8 |
| **Neo4j Browser** | Your Aura console URL | Open in browser, use `.env` credentials |

---

## 🔑 API & Technology Stack

| Component | Technology | Notes |
|-----------|-----------|-------|
| LLM (extraction + agents) | Groq `llama-3.3-70b-versatile` | 30 RPM free tier; auto key-rotation |
| LLM (enrichment + judge) | Google Gemini `gemini-2.0-flash` | SP1 contextual summaries, SP8 judge |
| Knowledge Graph DB | Neo4j Aura (cloud) | Free 200K nodes |
| Vector Store | Qdrant (local HNSW) | Persistent local mode |
| Agent Framework | LangGraph `0.1.x` | Stateful multi-agent graphs |
| Entity Dedup | rapidfuzz | Fuzzy string matching |
| NER / PII detection | spaCy `en_core_web_sm` | Named entity recognition |
| Experiment Tracking | MLflow | SQLite backend |
| Monitoring | Prometheus | `/metrics` endpoint |

> **⚠️ Rate Limits:** Groq free tier is 30 RPM. The pipeline automatically sleeps 2.5 s between calls and rotates across multiple API keys. If you get `429` errors, wait 60 seconds and retry.

---

## 🗂️ Datasets

| File | Used In | Description |
|------|---------|-------------|
| `TICKER_N.html` (SEC 10-K) | SP1 | Annual regulatory filings for 10 companies |
| `DataCoSupplyChainDataset.csv` (~96 MB) | SP2 | 180K supply chain transaction records |
| `DescriptionDataCoSupplyChain.csv` | Reference | Column schema descriptions |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|---------|
| `Neo4j connection failed` | Check VPN/firewall; verify `.env` credentials |
| `Groq 429 rate limit` | Wait 60 s; pipeline auto-retries with key rotation |
| `spaCy model not found` | `python -m spacy download en_core_web_sm` |
| `qdrant-client error` | `pip install qdrant-client==1.9.1` |
| `langgraph import error` | `pip install langgraph==0.1.19` |
| `OOM / memory crash` | Reduce `--max-files 10 --chunk-limit 100` |
| `Gemini 403 error` | Verify `GEMINI_API_KEY` in `.env` |

---

## 📖 Subproblem Summary

| # | Module | Key Technology | Typical Runtime |
|---|--------|---------------|-----------------|
| SP1 | Document Ingestion | BeautifulSoup, Gemini | 5–15 min (with Gemini) |
| SP2 | Temporal Knowledge Graph | Groq, Neo4j, rapidfuzz | 10–30 min |
| SP3 | Hybrid Retrieval | Qdrant, sentence-transformers | 2–5 min (indexing) |
| SP4 | Temporal Consistency | networkx, PPR, dateparser | Seconds |
| SP5 | Multi-Agent Orchestration | LangGraph, Groq | 1–3 min per query |
| SP6 | PII Redaction & Security | spaCy NER, regex, RBAC | Seconds |
| SP7 | LLMOps & PromptOps | MLflow, YAML registry | Seconds |
| SP8 | Evaluation & Monitoring | Gemini-as-Judge, Prometheus | 1–2 min |

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
