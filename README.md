# Amazon Agentic RAG: Product Question Answering

An end-to-end **agentic Retrieval-Augmented Generation (RAG)** system that answers new customer questions about Amazon products. It uses the product's own listing plus what other customers already said about it.

The project is built one feature at a time. Each stage is measured against a held-out test set, so every design choice is backed by numbers rather than demos.

> **Example:** *"Would this wolf mask fit a child?"* → the system retrieves the product specs ("one size fits most, 7.9 inch") and past answers from other buyers ("fit my 7 year old"). It answers with sources, or says it doesn't know.

---

## Roadmap

| # | Feature | What it shows | Status |
|---|---|---|---|
| 1 | **Data pipeline**: validation, cleaning, dedupe, labeled documents, leak-free test split | Data engineering for RAG | ✅ Done |
| 2 | **Retrieval**: embeddings, vector store, hybrid search (BM25 + dense), metadata filters | Search fundamentals | ✅ Done |
| 3 | **Evaluation (baseline)**: Recall@k, MRR, yes/no accuracy, LLM-as-judge | Measuring instead of guessing | ⏳ Next |
| 4 | **Grounded generation**: citations, abstention, question-type-aware answers | Hallucination control | ⬜ |
| 5 | **Reranking**: cross-encoder over hybrid candidates | Retrieval quality trade-offs | ⬜ |
| 6 | **Agentic layer**: routing between tools, query rewriting, multi-step reasoning | Agents | ⬜ |
| 7 | **Serving**: FastAPI + streaming + simple UI | Productionizing | ⬜ |
| 8 | **Observability**: tracing, latency, token cost | Operating LLM systems | ⬜ |
| 9 | **Guardrails**: prompt-injection in user content, off-topic handling | Safety | ⬜ |
| 10 | **Engineering**: Docker, CI, results table | Software quality | ⬜ |

---

## Dataset

[Amazon PQA](https://registry.opendata.aws/amazon-pqa/) (Product Question Answering), *masks* category.

| | Count |
|---|---|
| Questions (raw rows) | 51,295 |
| Products (ASINs) | 13,384 |
| Question types | 24,989 yes/no · 26,306 open (WH) |
| yes/no labels | 7,838 yes · 4,329 no · 12,822 neutral |

Each raw row is one question with its answers, plus a copy of the product's listing (title, brand, bullet points, description).

---

## Feature 1: Data pipeline

```
raw JSONL ──► load & validate ──► clean & dedupe ──► split ──► build documents
              (Pydantic)          (NFKC, merge dup   (held-out    (doc_type:
                                   questions, pick    test set)    product | qa)
                                   best product row)
```

**Outputs** (`data/processed/`)

| File | Contents |
|---|---|
| `documents.jsonl` | 59,386 searchable documents: **13,384** `product` + **46,002** `qa` |
| `eval_questions.jsonl` | **4,329** held-out test questions with gold answers and labels |
| `pipeline_report.json` | Counts for every step: rejected rows, duplicates merged, split sizes |

### Key design decisions

- **Two document types, labeled with `doc_type`.**
  - `product` documents hold seller facts: specs and materials.
  - `qa` documents hold customer experience: fit, comfort, fogging.
  - The label lets the agent pick a source later, cite where an answer came from, and lets evaluation measure which source helps.
- **Test set = new questions about known products.**
  - About 10% of questions come only from products with 2+ questions (9.7% of yes/no, 10.2% of WH).
  - Every product keeps at least one Q&A in the index. This mirrors the real use case.
- **Stable split.**
  - Each question is placed by a hash of its own id and the seed, not by its position in the data.
  - Pipeline fixes therefore don't reshuffle the test set, so scores from before and after a change stay comparable.
  - Example: making dedupe ignore punctuation removed 66 questions. With the old shuffle-based split, only 550 of ~4,370 test questions stayed in the test set; with the hash split, 1 of 50,331 questions changed side.
- **No leakage.**
  - A held-out question never appears in the index. Otherwise the system would just retrieve its own answer and the scores would be meaningless.
  - This is enforced by tests.
- **Duplicates merged.**
  - 960 repeated questions on the same product were merged, and their answers combined. Matching ignores case, punctuation and spacing ("220-240 v ?" = "220-240 V?").
  - Label disagreements between duplicates are counted, not hidden.

---

## Feature 2: Retrieval

```
question ──┬──► BM25 (keywords, stemmed) ──┐
           │                               ├──► Reciprocal Rank Fusion ──► top-k documents
           └──► bge-small embedding ───────┘
                 └► Qdrant (cosine, filtered by asin / doc_type)
```

**Two search scopes**

| Scope | Searches | Why |
|---|---|---|
| `search_product` | Only the asked-about product's documents | The direct source when the product has enough Q&A |
| `search_similar_products` | Q&A of the 20 most similar *other* products, found by comparing product-document embeddings | **70% of products have ≤ 3 documents**, so their own data rarely answers a new question. Customers of similar masks often already did. |

Every search supports `mode = "bm25" | "dense" | "hybrid"`, so evaluation can compare them on the same questions.

### Key design decisions

- **Local embedding model (`BAAI/bge-small-en-v1.5`, 384-dim).**
  - Reproducible with no account or API key, and the pinned version keeps results stable.
  - The data stays on the machine, and the model can later be fine-tuned on the dataset's 46k Q&A pairs.
  - The embedder sits behind a small interface, so other models (larger local or cloud) can be swapped in and compared.
- **Hybrid search.**
  - BM25 catches exact terms like "N95" and "size L"; embeddings catch meaning, for example that "fog my glasses" matches "glasses steam up".
  - RRF merges the two lists by rank, so their different score scales never need calibrating.
- **Qdrant server in Docker.**
  - Filters are applied inside the vector search, not afterwards, so a filtered query still returns k results.
  - Keyword payload indexes on `asin` and `doc_type` make filtered searches as fast as unfiltered ones.
  - Embedded local mode (`qdrant_url: null`) still works for quick experiments and is what the tests use.
- **Index safety.** A manifest records the model, a SHA-256 of `documents.jsonl` and the vector count. Loading refuses an index built from other data or another model.

**Index:** 59,386 vectors, built in ~90 s on an Apple Silicon laptop.

**Search latency** (median of 50 test questions, hybrid mode):

| Search | Embedded local mode | Qdrant server (Docker) |
|---|---|---|
| All documents | 24 ms | 13 ms |
| One product (`search_product`) | 225 ms | 13 ms |
| Similar products (`search_similar_products`) | 587 ms | 20 ms |

Local mode checks filters in plain Python. The server uses payload indexes, which is why the filtered searches got 17–29× faster.

---

## Quickstart

```bash
# 1. Environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Data (≈92 MB, not stored in git)
mkdir -p data/raw
curl -L -o data/raw/amazon_pqa_masks.json https://amazon-pqa.s3.amazonaws.com/amazon_pqa_masks.json

# 3. Run the pipeline (~3 s)
.venv/bin/python -m src.pipeline.run

# 4. Start the Qdrant vector database (Docker)
docker compose up -d

# 5. Build the search index (~1.5 min, downloads the embedding model once)
.venv/bin/python -m src.retrieval.build_index

# 6. Tests (no Docker needed)
.venv/bin/pytest
```

```python
import yaml
from src.retrieval.retriever import Retriever

retriever = Retriever.from_config(yaml.safe_load(open("config.yaml"))["retrieval"])
retriever.search_product("Would this fit a child?", asin="B0111X2UWU", k=3)
retriever.search_similar_products("Would this fit a child?", asin="B0111X2UWU", k=3)
```

Settings such as the test-set fraction, seed and paths live in [`config.yaml`](config.yaml).

---

## Project structure

```
├── config.yaml              # pipeline + retrieval settings
├── docker-compose.yml       # Qdrant server (pinned version, localhost only, persistent volume)
├── src/pipeline/
│   ├── models.py            # Pydantic schemas: RawRecord, Product, Question, Document, EvalQuestion
│   ├── load.py              # stream + validate raw JSONL
│   ├── clean.py             # normalize text, merge duplicates, resolve product info
│   ├── split.py             # leak-free, hash-based, stable test split
│   ├── documents.py         # build product / qa documents
│   └── run.py               # CLI entry point, writes outputs + report
├── src/retrieval/
│   ├── store.py             # documents in memory + filter masks
│   ├── embedder.py          # embedding model interface (local sentence-transformers)
│   ├── bm25_index.py        # keyword search
│   ├── dense_index.py       # Qdrant vector search with filters
│   ├── fusion.py            # Reciprocal Rank Fusion
│   ├── retriever.py         # bm25 / dense / hybrid modes, the two search scopes
│   └── build_index.py       # CLI: embed documents, build + save indexes and manifest
├── tests/
│   ├── test_pipeline.py     # dedupe, product resolution, determinism, leakage
│   └── test_retrieval.py    # modes, filters, scopes, RRF, stale-index check
└── data/                    # raw, processed, index and Qdrant storage (git-ignored)
```

## Tech stack

Python 3.12 · Pydantic · PyYAML · pytest · sentence-transformers · Qdrant (Docker) · bm25s. More tools will be added with each feature.
