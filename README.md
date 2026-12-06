# Amazon Agentic RAG: Product Question Answering

An end-to-end **agentic Retrieval-Augmented Generation (RAG)** system that answers new customer questions about Amazon products. It uses the product's own listing plus what other customers already said about it.

The project is built one feature at a time. Each stage is measured against a held-out test set, so every design choice is backed by numbers rather than demos.

> **Example:** *"Would this wolf mask fit a child?"* → the system retrieves the product specs ("one size fits most, 7.9 inch") and past answers from other buyers ("fit my 7 year old"). It answers with sources. If the product's own data doesn't answer the question, it says so and leaves the question for the seller or other buyers.

---

## Roadmap

| # | Feature | What it shows | Status |
|---|---|---|---|
| 1 | **Data pipeline**: validation, cleaning, dedupe, labeled documents, leak-free test split | Data engineering for RAG | ✅ Done |
| 2 | **Retrieval**: embeddings, vector store, hybrid search (BM25 + dense), metadata filters | Search fundamentals | ✅ Done |
| 3 | **Evaluation (baseline)**: LLM relevance judge checked against human labels; Hit@k, MRR, nDCG with confidence intervals | Measuring instead of guessing | ⏳ In progress |
| 4 | **Grounded generation**: citations, abstention ("not answered yet, the seller or buyers can answer"), question-type-aware answers, yes/no accuracy | Hallucination control | ⬜ |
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

**Product scope only.** `search_product` searches only the asked-about product's own listing and Q&A. Answers never come from another product: a similar mask's voltage, ingredients or sizing says nothing reliable about this one. When the product's own data has no answer, the question is left for the seller or other buyers, the way Amazon Q&A works. This matters because **70% of products have ≤ 3 documents**, so "not answered yet" is a frequent and correct outcome.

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

Local mode checks filters in plain Python. The server uses payload indexes, which is why the product search got 17× faster.

---

## Feature 3: Evaluation

Search returns the *closest* documents, but closest is not always *correct*. Asked "Do any of the masks contain coconut oil?", search returns four close questions about fragrance, lemongrass and gluten, and none of them mentions coconut oil. Evaluation measures how often the top results actually answer the question.

```
test question ──► rank: 3 modes, own product, top 10 ──► pool unique (question, document) pairs
                                                              │
                         LLM judge: 0 not relevant · 1 on topic · 2 answers
                                                              │
         ~50 human labels ──► Cohen's kappa ──► trust the judge? ──► answerable rate
                                                                      + Hit@1, Hit@5, MRR@10, nDCG@10 (95% CI)
                                                                        on answerable questions
```

### Key design decisions

- **Pooling, like TREC.**
  - Every mode is run on the product's own documents, and the union of their top 10 is judged once.
  - Judgments are cached by `(question_id, doc_id)`, so a new method (such as a reranker) only pays for documents nobody has judged yet.
- **An independent judge.**
  - The embedding model can't grade itself: by definition its closest result would always be "right", and dense search would always win.
  - The judge is an OpenAI model (`gpt-6-luna`) behind a small `Judge` interface. Answers will be generated with Claude in feature 4, so a different model family judges retrieval, which avoids a model favoring text that looks like its own.
  - The judge sees the question, the product and one document, but not the real customer answer, so it judges usefulness rather than agreement with one person.
- **The judge is checked, not trusted.**
  - Two hand-labeled sets (`src.evaluation.label`), compared with the judge using Cohen's kappa and a confusion matrix:
    - **Dev set:** 50 same-product pairs, balanced across the judge's labels. Used to rewrite the prompt.
    - **Held-out set:** 54 pairs of the showcase product, 2 per test question (`--asin B01MDK70V9`). Never used for tuning, so it gives the honest number.
  - Each prompt version has its own cache (`judgments_v1.jsonl`, `judgments_v2.jsonl`), so judgments from different prompts never mix.

| Judge prompt | Set | Exact agreement | Kappa, answers vs not (95% CI) |
|---|---|---|---|
| v1: "answers fully or with useful specifics" | dev | 42% | 0.23 [−0.04–0.46] |
| v2: strict, partial or adjacent info is not an answer | dev | 74% | 0.24 [−0.11–0.62] |
| v2 | held-out | 72% | 0.52 [0.27–0.76] |
| v2 | held-out, adjudicated | 85% | **0.86 [0.70–1.00]** |

  - v1 called partial answers "answers" ("filters fumes" for a resin-fumes question). v2 fixed that; the dev kappa stays noisy because the set has only 6 human "answers".
  - **Adjudication.** The 11 held-out pairs where human and judge disagreed on "answers it" were reviewed one by one. 8 were human slips (the exact same question answered by the seller, labeled 0; FDA approval read as FSA coverage) and were corrected; 3 stayed with the human label. Raw labels stay in `human_labels_B01MDK70V9.jsonl`, corrections (with `original_label`) in `human_labels_adjudicated_B01MDK70V9.jsonl`, and both kappas are reported, since adjudication moves labels toward one side by nature.
  - After adjudication the judge is trusted for the pilot (kappa 0.86, near-perfect). The 3 remaining misses share one pattern: the judge is too strict on implied answers ("works worldwide, 110v or 220v" for a 240 V question), so v2 slightly *under*-counts answers.
- **Numbers come with uncertainty.**
  - Every headline metric has a 95% bootstrap confidence interval over questions, so a small gap between modes isn't mistaken for a real win.
  - Results are sliced by question type and by how many Q&A the product has.
- **Answerable rate first.** This is the share of test questions where any mode found a document of the product itself that answers it. The other questions have no answer in the data, so the right behaviour there (feature 4) is "not answered yet, the seller or other buyers can answer".
- **Ranking metrics on answerable questions only.** Hit@k (an answering document in the top k), MRR (how high the first one is) and nDCG (graded quality of the whole top 10) are computed only where an answer exists, so missing data isn't counted as a search failure.

**Cost control.**
- A stable 200-question pilot comes first: all 27 test questions of the showcase product (LED mask B01MDK70V9) plus a hash-chosen sample, about 2,000 same-product pairs. It reports measured tokens and cost.
- The full run (roughly 40k same-product pairs, estimated from the pilot) goes through the Batch API at half price.

**Pilot results** (200 questions incl. all 27 of the LED mask, judge prompt v2, ~2,100 judged pairs for $0.15):

- Answerable from the product's own data: **40.5%** (81 questions). The other 59.5% should get "not answered yet, the seller or other buyers can answer".
- On the 81 answerable questions:

| Mode | Hit@1 | Hit@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.51 [0.40–0.61] | 0.84 [0.75–0.91] | 0.65 [0.57–0.73] | 0.70 [0.64–0.75] |
| Dense | 0.59 [0.48–0.69] | 0.94 [0.89–0.99] | 0.74 [0.67–0.81] | 0.78 [0.73–0.82] |
| Hybrid | 0.59 [0.49–0.69] | 0.94 [0.89–0.99] | 0.74 [0.67–0.80] | 0.77 [0.73–0.82] |

- Dense and hybrid tie and both beat BM25, though the intervals overlap. When an answer exists, it is almost always in the top 5; the bigger gap is missing data, not ranking.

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

# 6. Tests (no Docker or API key needed)
.venv/bin/pytest

# 7. Evaluation (needs OPENAI_API_KEY in .env, see .env.example)
.venv/bin/python -m src.evaluation.run rank --pilot
.venv/bin/python -m src.evaluation.run judge --pilot          # live calls; add --batch for large runs
.venv/bin/python -m src.evaluation.label label                # label ~50 pairs yourself
.venv/bin/python -m src.evaluation.label agree                # judge vs human agreement (dev set)
.venv/bin/python -m src.evaluation.label label --asin B01MDK70V9   # held-out set: one product's questions
.venv/bin/python -m src.evaluation.label agree --asin B01MDK70V9 --adjudicated
.venv/bin/python -m src.evaluation.run score --pilot
```

```python
import yaml
from src.retrieval.retriever import Retriever

retriever = Retriever.from_config(yaml.safe_load(open("config.yaml"))["retrieval"])
retriever.search_product("Would this fit a child?", asin="B0111X2UWU", k=3)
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
│   ├── retriever.py         # bm25 / dense / hybrid modes, product-scoped search
│   └── build_index.py       # CLI: embed documents, build + save indexes and manifest
├── src/evaluation/
│   ├── pool.py              # run all modes, pool (question, document) pairs, stable pilot sample
│   ├── judge.py             # LLM relevance judge (OpenAI, live or Batch API) + judgment cache
│   ├── metrics.py           # Hit@k, MRR, nDCG, bootstrap CI, Cohen's kappa
│   ├── label.py             # CLI: human labels + agreement with the judge
│   └── run.py               # CLI: rank, judge, collect, score
├── tests/
│   ├── test_pipeline.py     # dedupe, product resolution, determinism, leakage
│   ├── test_retrieval.py    # modes, filters, product scope, RRF, stale-index check
│   └── test_evaluation.py   # metrics, judgment cache, scoring, human sample (no API calls)
└── data/                    # raw, processed, index and Qdrant storage (git-ignored)
```

## Tech stack

Python 3.12 · Pydantic · PyYAML · pytest · sentence-transformers · Qdrant (Docker) · bm25s · OpenAI (relevance judge). More tools will be added with each feature.
