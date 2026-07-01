# GDPR Legal Advisory System

An agentic AI system that answers GDPR questions in Serbian, written for non-lawyers. Built with **LangGraph**, a **hybrid RAG pipeline**, and a **self-correcting multi-agent graph** that iteratively researches, evaluates, and drafts legally grounded reports.

---

## What It Does

A user asks a plain-language question in Serbian — e.g. *"Does my client have the right to demand I delete all their data?"* — and the system:

1. Rewrites the question into a standalone query (handles follow-up questions in chat)
2. Extracts GDPR concepts and search keywords
3. Retrieves relevant GDPR articles from a local vector database (RAG)
4. Searches the web for real court rulings and DPA decisions (Tavily)
5. Drafts a structured legal opinion with citations
6. Runs a hallucination-detection evaluator that rejects unsupported claims
7. Loops back to redraft if rejected (up to 3 times), then surfaces a final report
8. Serves everything through a Streamlit chat UI with source attribution

Every report is bookended with a mandatory disclaimer: *"OBRAZOVNI ALAT — NIJE PRAVNI SAVET."*

---

## Architecture

### Agent Graph (LangGraph)

```
START
  └─► contextualize          (rewrite follow-up to standalone question)
        └─► legal_analytics  (extract GDPR concepts + keywords)
              ├─► researcher  (RAG search over local GDPR corpus)
              └─► case_law    (Tavily web search for court rulings)
                    └─► drafter ◄──────────────────────┐
                          └─► evaluator                  │
                                ├─► [approved] → END     │
                                └─► [rejected] ──────────┘
                                      (max 3 revisions)
```

### Nodes

| Node | Model | Role |
|------|-------|------|
| `contextualize` | llama-3.1-8b-instant | Rewrites follow-up questions into standalone queries using conversation history |
| `legal_analytics` | llama-3.1-8b-instant | Translates layperson question into GDPR concepts and search keywords (JSON output) |
| `researcher` | — | RAG retrieval over local GDPR PDF corpus |
| `case_law` | llama-4-scout-17b-16e-instruct | Web search for CJEU rulings and DPA decisions via Tavily |
| `drafter` | gemini-2.0-flash | Extracts cited claims, then writes a 3-part structured legal opinion |
| `evaluator` | gemini-2.0-flash | Hallucination detection: deterministic URL/source gate + LLM judge |

## RAG Pipeline

The retrieval system combines three signals fused via **Reciprocal Rank Fusion (RRF)**:

```
User query (Serbian)
    └─► Translate to English (Groq LLM)
          ├─► Dense search   (ChromaDB + BAAI/bge-m3 embeddings)
          └─► Sparse search  (BM25Okapi over same chunks)
                └─► RRF fusion (top-20 candidates)
                      └─► Cross-encoder reranker (BAAI/bge-reranker-v2-m3)
                            └─► Top-k chunks → legal_sources
```

**Key design decisions:**

- **BGE-M3** chosen for strong multilingual legal text retrieval
- **Translation to English before search**: the GDPR corpus is in English; translating the Serbian query before embedding bridges the language gap more reliably than cross-lingual embeddings alone
- **BM25 + dense fusion**: dense retrieval catches semantic matches; BM25 catches exact article/clause numbers that embeddings tend to miss
- **Cross-encoder reranker** as a final precision step, applied after cheap RRF narrowing to a manageable candidate set

### GDPR-Aware Document Chunking

`EmbeddingPipeline` in `embedding.py` implements structure-aware chunking that preserves GDPR's internal hierarchy:

- Splits at natural GDPR boundaries: **Chapter → Section → Article → Recital**
- Each chunk carries structured metadata: `{chapter, section, article, recital}`
- **Footnote filtering**: detects and removes EU Official Journal footnotes that break across lines, preventing them from polluting retrieval chunks
- Prefixes each embedded text with its structural position (`"Clan 17. ..."`) to improve retrieval relevance for article-specific queries

### Multi-Query Expansion

`multiquery.py` generates N reformulations of each query (layperson phrasing, legal terminology, article-number variants) and fuses their result lists via RRF — improving recall on ambiguous or colloquial questions.

---

## Hallucination Guard

The evaluator applies a **two-layer check**:

1. **Deterministic gate**: every claim in `draft_claims` must carry a `source_url` or `article` reference that actually exists in `legal_sources` or `case_sources`. Fail → auto-reject before any LLM call is made.
2. **LLM judge**: `gemini-2.0-flash` acting as a "devil's advocate" scores each claim for grounding in the retrieved sources. Fail → critique written, drafter loops with targeted feedback.

Both layers must pass for `approved = True`. This prevents the LLM from hallucinating that a claim is grounded even when no matching source exists.

---

## Streamlit Chat UI (`src/chat.py`)

- **Multi-turn conversation** via LangGraph `MemorySaver` (state persists across turns within a session)
- **Real-time streaming** using `graph.stream()` with per-node status labels visible to the user
- **Source attribution panel**: collapsible expander listing all RAG and web sources with clickable URLs
- **RAG context viewer**: shows the exact text chunks retrieved for each response
- **Session management**: each browser tab gets its own `thread_id`; "New conversation" button resets state

---

## Evaluation (`eval/`)

### `critic_eval.py` — Hallucination Detection Benchmark

Evaluates the evaluator node in isolation against labeled claim pairs.

- **Input**: `data/test_claims.json` — `{claim, source_url, label: "supported"|"hallucination"}`
- **Metrics**: Recall (primary — a missed hallucination ships to the user), Precision, Accuracy
- **Model comparison**: `llama-3.1-8b-instant` vs `llama-3.3-70b-versatile`
- Supports `--runs N` for multi-pass averaging to reduce variance

### `testset_generator.py` — Automated Test Set Generation

Uses `llama-3.3-70b-versatile` to generate ground-truth labels for 26 GDPR questions:
- `expected_article`, `acceptable_articles`
- `expected_concepts`, `expected_keywords`
- Output: `data/testset_legal.json`

---

## Project Structure

```
agentic_ai_project/
├── src/
│   ├── chat.py                     # Streamlit UI entry point
│   └── legal_advisor/
│       ├── agent.py                # LangGraph graph, all agent nodes
│       ├── rag.py                  # LegalRAG: orchestrates hybrid retrieval
│       ├── vectorstore.py          # ChromaDB wrapper
│       ├── embedding.py            # EmbeddingPipeline: chunking + embedding
│       ├── hybrid.py               # BM25Index + RRF fusion
│       ├── multiquery.py           # Multi-query expansion
│       ├── normalize.py            # Text normalization / tokenization
│       └── data_loader.py          # PDF loader (PyMuPDF)
├── eval/
│   ├── critic_eval.py              # Evaluator node benchmark
│   └── testset_generator.py        # LLM-generated test set
├── data/
│   ├── testset_legal.json          # Generated GDPR Q&A test set
│   └── test_claims.json            # Labeled claims for hallucination eval
├── main.py                         # CLI entry point (single question)
└── pyproject.toml                  # uv project
```

---

## Setup

**Prerequisites**: Python ≥ 3.14, [uv](https://docs.astral.sh/uv/)

```bash
# Install dependencies
uv sync

# Configure API keys in .env
# GROQ_API_KEY, TAVILY_API_KEY, GOOGLE_API_KEY, DATA_DIR, CHROMA_DIR

# Run the Streamlit chat UI
streamlit run src/chat.py

# Run a single question from the CLI
python main.py

# Generate the evaluation test set
python eval/testset_generator.py

# Run hallucination detection benchmark
python eval/critic_eval.py
python eval/critic_eval.py --runs 3
```

The first run builds the ChromaDB vector store from PDFs in `DATA_DIR` (one-time cost, then persisted to `CHROMA_DIR`).

---

## Design Notes

**Why LangGraph over a simple chain?** The drafter ↔ evaluator feedback loop requires stateful iteration with conditional routing. LangGraph's `add_conditional_edges` handles this cleanly, and the graph makes the data flow explicit and auditable.

**Why hybrid retrieval?** Pure dense search misses exact article numbers ("Article 17"). Pure BM25 misses semantic paraphrases. Fusing both with RRF outperforms either alone on legal text.

**Why translate to English before embedding?** The source corpus (official GDPR text) is in English. Embedding Serbian queries against English documents in the same space produces poor alignment; a lightweight translation step eliminates the cross-lingual gap without requiring a separate multilingual embedding model.

**Why a deterministic URL gate before the LLM evaluator?** LLMs can hallucinate that a claim is grounded even when no matching source exists. The deterministic check is cheap, zero-cost to run, and catches the entire class of fabricated citations before wasting an LLM call.

**Rate-limit resilience**: `ask_json()` in `agent.py` implements exponential backoff with jitter, parses `Retry-After` headers from 429 responses, and falls back to `json_repair` for malformed JSON — making the system robust against free-tier API throttling without manual intervention.
