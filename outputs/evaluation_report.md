# AMT-GraphRAG Evaluation Report

**Generated:** May 29, 2026 at 08:39 AM
**Evaluation LLM:** llama-3.3-70b-versatile (via Groq API)
**Total Questions Evaluated:** 20
**Data Sources:** SEC 10-K Filings (AAPL, AMZN, GOOGL, IBM)

---

## 1. Executive Summary

This report presents the evaluation results of the AMT-GraphRAG pipeline, an advanced
Retrieval-Augmented Generation system built for financial document analysis. The system
processes SEC 10-K filings from major technology companies (Apple, Amazon, Alphabet/Google,
and IBM) and is evaluated against a gold standard dataset of 20 domain-specific questions.

**Overall System Grade: Good (75.4%)**

## 2. Aggregate Performance Metrics

| Metric | Average | Min | Max |
|--------|---------|-----|-----|
| Faithfulness | 1.000 | 1.000 | 1.000 |
| Context Relevance | 0.321 | 0.250 | 0.500 |
| Answer Correctness | 0.860 | 0.600 | 1.000 |
| **Overall Score** | **0.754** | 0.655 | 0.850 |

### Metric Definitions

- **Faithfulness (0–1):** Fraction of claims in the generated answer that are supported by the context. Higher is better.
- **Context Relevance (0–1):** How relevant the retrieved context chunks are to the query. Scored 0–3 per chunk and normalized.
- **Answer Correctness (0–1):** Factual accuracy of the generated answer compared to the gold standard.
- **Overall Score:** Weighted combination: 40% Faithfulness + 30% Context Relevance + 30% Answer Correctness.

## 3. Performance by Difficulty Level

| Difficulty | Questions | Avg Faithfulness | Avg Context Rel. | Avg Correctness | Avg Overall |
|------------|-----------|-----------------|-----------------|-----------------|-------------|
| Easy | 9 | 1.000 | 0.296 | 0.867 | 0.749 |
| Medium | 8 | 1.000 | 0.344 | 0.875 | 0.766 |
| Hard | 3 | 1.000 | 0.333 | 0.800 | 0.740 |

## 4. Per-Question Evaluation Results

| # | Question (truncated) | Faith. | Ctx Rel. | Correct. | Overall |
|---|---------------------|--------|----------|----------|---------|
| 1 | Where is Apple Inc. headquartered according t… | 1.000 | 0.250 | 1.000 | 0.775 |
| 2 | On which stock exchange is Apple common stock… | 1.000 | 0.250 | 0.800 | 0.715 |
| 3 | What was Alphabet's consolidated revenue for … | 1.000 | 0.417 | 1.000 | 0.825 |
| 4 | What was Alphabet's operating income and oper… | 1.000 | 0.417 | 0.800 | 0.765 |
| 5 | Who is the CEO of IBM and when did they becom… | 1.000 | 0.250 | 0.800 | 0.715 |
| 6 | Who is IBM's Chief Financial Officer? | 1.000 | 0.250 | 0.800 | 0.715 |
| 7 | Where is IBM incorporated and what is its hea… | 1.000 | 0.250 | 0.800 | 0.715 |
| 8 | What is Amazon's total leased and owned squar… | 1.000 | 0.250 | 0.600 | 0.655 |
| 9 | Who is the CEO of Amazon and what key executi… | 1.000 | 0.250 | 1.000 | 0.775 |
| 10 | What was Apple's total gross unrecognized tax… | 1.000 | 0.250 | 0.800 | 0.715 |
| 11 | What was the aggregate market value of Amazon… | 1.000 | 0.250 | 0.800 | 0.715 |
| 12 | What legal risks does Alphabet (Google) face … | 1.000 | 0.333 | 0.800 | 0.740 |
| 13 | What is Alphabet's state of incorporation and… | 1.000 | 0.250 | 1.000 | 0.775 |
| 14 | What were Alphabet's research and development… | 1.000 | 0.417 | 0.800 | 0.765 |
| 15 | What were Alphabet's cost of revenues and ope… | 1.000 | 0.417 | 0.800 | 0.765 |
| 16 | What types of properties does Amazon lease an… | 1.000 | 0.250 | 1.000 | 0.775 |
| 17 | What is Apple's IRS Employer Identification N… | 1.000 | 0.500 | 1.000 | 0.850 |
| 18 | Who signs Alphabet's annual report as its pri… | 1.000 | 0.333 | 0.800 | 0.740 |
| 19 | What trading symbols does Alphabet use for it… | 1.000 | 0.333 | 0.800 | 0.740 |
| 20 | Compare Alphabet's financial performance betw… | 1.000 | 0.500 | 1.000 | 0.850 |

## 5. System Architecture

The AMT-GraphRAG pipeline consists of 8 integrated subproblems:

| Component | Description | Technology |
|-----------|-------------|------------|
| SP1: Ingestion | Document parsing and contextual enrichment | Unstructured, Gemini |
| SP2: Knowledge Graph | Entity extraction and graph construction | Neo4j Aura, Groq LLM |
| SP3: Retrieval | Hybrid search (vector + graph) | Qdrant, Neo4j, RRF |
| SP4: Temporal | Time-aware query resolution | SpaCy, Groq |
| SP5: Agents | Multi-agent orchestration with reflection | LangGraph, Groq |
| SP6: Security | PII redaction and RBAC access control | SpaCy NER, Regex |
| SP7: LLMOps | Model management and experiment tracking | MLflow |
| SP8: Evaluation | LLM-as-judge metrics and drift detection | Groq, Prometheus |

## 6. Evaluation Methodology

### Gold Standard Dataset
- **Size:** 20 question-answer pairs
- **Sources:** SEC 10-K filings from AAPL, AMZN, GOOGL, IBM
- **Categories:** Factual, Reasoning, Multi-hop
- **Difficulty levels:** Easy, Medium, Hard

### LLM-as-Judge Approach
- **Judge Model:** Llama-3.3-70b-versatile (via Groq API)
- **Evaluation Metrics:** Faithfulness (claim verification), Context Relevance (chunk scoring), Answer Correctness (gold standard comparison)
- **Scoring:** Deterministic prompts (temperature=0.0) with structured JSON output parsing

## 7. Conclusion

The AMT-GraphRAG pipeline demonstrates **good performance** with room for improvement. 
Context retrieval quality could be enhanced with better chunk segmentation and entity linking.

---

*Report generated automatically by the SP8 Evaluation Pipeline on May 29, 2026 at 08:39 AM.*