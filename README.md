# Amazon Agentic RAG: Product Question Answering

An end-to-end **agentic Retrieval-Augmented Generation (RAG)** system that answers new customer questions about Amazon products. It uses the product's own listing plus what other customers already said about it.

The project is built one feature at a time. Each stage is measured against a held-out test set, so every design choice is backed by numbers rather than demos.

> **Example:** *"Would this wolf mask fit a child?"* → the system retrieves the product specs ("one size fits most, 7.9 inch") and past answers from other buyers ("fit my 7 year old"). It answers with sources, or says it doesn't know.

---

## Roadmap

| # | Feature | What it shows | Status |
|---|---|---|---|
| 1 | **Data pipeline**: validation, cleaning, dedupe, labeled documents, leak-free test split | Data engineering for RAG | ✅ Done |
| 2 | **Retrieval**: embeddings, vector store, hybrid search (BM25 + dense), metadata filters | Search fundamentals | ⏳ Next |
| 3 | **Evaluation (baseline)**: Recall@k, MRR, yes/no accuracy, LLM-as-judge | Measuring instead of guessing | ⬜ |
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
| `documents.jsonl` | 59,407 searchable documents: **13,384** `product` + **46,023** `qa` |
| `eval_questions.jsonl` | **4,374** held-out test questions with gold answers and labels |
| `pipeline_report.json` | Counts for every step: rejected rows, duplicates merged, split sizes |

### Key design decisions

- **Two document types, labeled with `doc_type`.**
  - `product` documents hold seller facts: specs and materials.
  - `qa` documents hold customer experience: fit, comfort, fogging.
  - The label lets the agent pick a source later, cite where an answer came from, and lets evaluation measure which source helps.
- **Test set = new questions about known products.**
  - About 10% of questions come only from products with 2+ questions, stratified by question type, with a fixed seed.
  - Every product keeps at least one Q&A in the index. This mirrors the real use case.
- **No leakage.**
  - A held-out question never appears in the index. Otherwise the system would just retrieve its own answer and the scores would be meaningless.
  - This is enforced by tests.
- **Duplicates merged.**
  - 894 repeated questions on the same product were merged, and their answers combined.
  - Label disagreements between duplicates are counted, not hidden.

---

## Quickstart

```bash
# 1. Environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Data (≈92 MB, not stored in git)
mkdir -p data/raw
curl -L -o data/raw/amazon_pqa_masks.json https://amazon-pqa.s3.amazonaws.com/amazon_pqa_masks.json

# 3. Run the pipeline (~3 s)
.venv/bin/python -m src.pipeline.run

# 4. Tests
.venv/bin/pytest
```

Settings such as the test-set fraction, seed and paths live in [`config.yaml`](config.yaml).

---

## Project structure

```
├── config.yaml              # pipeline settings
├── src/pipeline/
│   ├── models.py            # Pydantic schemas: RawRecord, Product, Question, Document, EvalQuestion
│   ├── load.py              # stream + validate raw JSONL
│   ├── clean.py             # normalize text, merge duplicates, resolve product info
│   ├── split.py             # leak-free, stratified, deterministic test split
│   ├── documents.py         # build product / qa documents
│   └── run.py               # CLI entry point, writes outputs + report
├── tests/test_pipeline.py   # dedupe, product resolution, determinism, leakage
└── data/                    # raw + processed data (git-ignored)
```

## Tech stack

Python 3.9+ · Pydantic · PyYAML · pytest. More tools will be added with each feature.
