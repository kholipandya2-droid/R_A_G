# Hybrid RAG — How It Works

## What is RAG?

RAG (Retrieval-Augmented Generation) is a technique where instead of asking an LLM to answer from its training data, you:

1. **Retrieve** relevant chunks from your own documents
2. **Feed** those chunks as context to the LLM
3. **Generate** an answer grounded only in that context

This prevents hallucination and keeps answers tied to your data.

---

## The Pipeline

```
Your Document
     │
     ▼
 [Chunking]
     │
     ▼
 [Embedding]          [BM25 Index]
     │                     │
     ▼                     │
 [FAISS Index]             │
     │                     │
     └──────────┬──────────┘
                ▼
        [Hybrid Retrieval]   ← query comes in here
                │
                ▼
        [CrossEncoder Reranking]
                │
                ▼
        [LLM Answer Generation]
                │
                ▼
          Final Answer
```

---

## Step-by-Step Breakdown

### 1. Ingestion (One-time)

**Load → Clean → Chunk → Deduplicate → Index**

- Your `.txt`, `.pdf`, or `.csv` file is loaded into `Document` objects
- Text is cleaned (whitespace normalized)
- Split into overlapping chunks of ~800 characters with 120 character overlap
  - Overlap ensures context isn't lost at chunk boundaries
- Duplicate chunks are removed to reduce index size and improve latency
- Two indexes are built:
  - **FAISS** — stores dense vector embeddings (semantic meaning)
  - **BM25** — stores term frequencies (keyword matching)
- Both indexes are saved to disk under `artifacts/`

---

### 2. Embedding Model (`all-MiniLM-L6-v2`)

- Converts text into a 384-dimensional vector
- Captures **semantic meaning** — "car" and "automobile" will have similar vectors
- Used to build the FAISS index and to embed the query at retrieval time

---

### 3. Hybrid Retrieval (BM25 + FAISS)

Two retrievers run in parallel on every query:

| Retriever | Type | Good At |
|-----------|------|---------|
| BM25 | Sparse / Keyword | Exact term matches, rare words |
| FAISS | Dense / Semantic | Meaning-based matches, paraphrases |

Results are fused using `EnsembleRetriever` with weights:
- **0.4** → BM25
- **0.6** → FAISS (semantic gets slightly more trust)

This hybrid approach consistently outperforms either retriever alone.

---

### 4. CrossEncoder Reranking (`ms-marco-MiniLM-L-6-v2`)

- The fused retriever returns top-12 candidate chunks
- The CrossEncoder scores each `(query, chunk)` pair together
- Unlike embeddings which encode query and chunk separately, the CrossEncoder reads **both at once** — giving much more accurate relevance scores
- Chunks are re-sorted by score, top-5 are kept

**Why rerank?**
Retrieval is fast but approximate. Reranking is slower but precise. Doing both gives you speed + accuracy.

---

### 5. LLM Answer Generation (Groq — `llama-3.1-8b-instant`)

- Top-5 reranked chunks are formatted into a context block
- Passed to the LLM with a strict prompt:
  - Answer only from the provided context
  - Do not hallucinate
  - If context is insufficient, say so
- The LLM generates a fluent natural language answer
- The answer is grounded entirely in your document — not the LLM's training data

---

## Why Each Component Matters

```
BM25 alone       → misses semantic matches ("car" won't match "automobile")
FAISS alone      → misses exact keyword matches, can drift semantically
Hybrid           → best of both worlds
No reranking     → top retrieved chunk may not be the most relevant
With reranking   → precise relevance scoring before sending to LLM
LLM alone        → hallucination risk, not tied to your data
RAG              → grounded, accurate, document-specific answers
```

---

## File Structure

```
rag_langchain_min/
├── app.py              # Core pipeline: ingest, retrieve, rerank, answer
├── llm.py              # LLM configuration (Groq via OpenAI-compatible API)
├── artifacts/
│   ├── docs.json       # Persisted chunks (used to rebuild BM25 on load)
│   └── faiss/          # Persisted FAISS vector index
│       ├── index.faiss
│       └── index.pkl
└── data/
    └── rag_large_context.txt   # Your source document
```

---

## Key Design Decisions

- **Chunk overlap (120 chars)** — prevents answers from being cut off at boundaries
- **Deduplication** — removes repeated chunks to reduce noise and improve latency
- **Persist to disk** — FAISS and docs.json are saved so ingestion only runs once
- **Weights (0.6 dense / 0.4 sparse)** — semantic search trusted slightly more, tunable
- **fused_k=12 → final_k=5** — retrieve wide, rerank narrow for precision
