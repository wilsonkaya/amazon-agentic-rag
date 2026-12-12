# Amazon Agentic RAG: Product Question Answering

An end-to-end **Retrieval-Augmented Generation (RAG)** system that answers new customer questions about Amazon products. It uses the product's own listing plus what other customers already said about it.

The project is built one feature at a time. Each stage is measured against a held-out test set, so every design choice is backed by numbers rather than demos. That includes the choice not to add an agent: the project set out to be agentic, and the measurements showed a fixed pipeline is the better fit ([feature 6](#feature-6-agentic-layer-considered-not-built)).

> **Example:** *"Would this wolf mask fit a child?"* → the system retrieves the product specs ("one size fits most, 7.9 inch") and past answers from other buyers ("fit my 7 year old"). It answers with sources. If the product's own data doesn't answer the question, it says so and leaves the question for the seller or other buyers.

---

## Roadmap

| # | Feature | What it shows | Status |
|---|---|---|---|
| 1 | **Data pipeline**: validation, cleaning, dedupe, labeled documents, leak-free test split | Data engineering for RAG | ✅ Done |
| 2 | **Retrieval**: embeddings, vector store, hybrid search (BM25 + dense), metadata filters | Search fundamentals | ✅ Done |
| 3 | **Evaluation (baseline)**: LLM relevance judge checked against human labels; Hit@k, MRR, nDCG with confidence intervals | Measuring instead of guessing | ✅ Done |
| 4 | **Grounded generation**: answers only from the product's documents with citations, "No answer yet." otherwise, conflicting answers reported as different opinions, yes/no accuracy | Hallucination control | ✅ Done (test targets missed by the judge's count; a blind human check of 60 answers puts false answers inside the limit and leaves missed answers open, see results) |
| 5 | **Reranking**: cross-encoder over hybrid candidates | Retrieval quality trade-offs | ✅ Done (measured, not adopted: hybrid stays) |
| 6 | **Agentic layer**: routing between tools, query rewriting, multi-step reasoning | Knowing when not to use an agent | ➖ Considered, not built (see below) |
| 7 | **Serving**: FastAPI + simple UI (streaming considered, not built) | Productionizing | ✅ Done (runs locally; not published before guardrails) |
| 8 | **Observability**: tracing, latency, token cost | Operating LLM systems | ⬜ |
| 9 | **Guardrails**: prompt-injection in user content, off-topic handling | Safety | ⬜ |
| 10 | **Engineering**: Docker, CI, results table | Software quality | ⬜ |

**Build order for the remaining features:** API (7) → demo page (7), local only → guardrails (9) → deployment on AWS (10) → observability (8). Nothing is published before the guardrails are in place: the questions and the customer text are untrusted input, and that has to be handled before anyone outside can reach the system.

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

### Licence and attribution

- **Licence:** the dataset is released under the [Community Data License Agreement – Permissive, Version 1.0](https://cdla.dev/permissive-1-0/) (CDLA-Permissive-1.0). It is provided as is, without warranty.
- **Source:** Amazon-PQA was accessed on 2026-11-30 from https://registry.opendata.aws/amazon-pqa. The data provider is Amazon.
- **Changes made here:** the data is not used as published. This project keeps the *masks* category only, cleans the text, removes duplicates, and turns each listing and each question with its answers into a separate document (feature 1). The data itself is not stored in this repository.
- **Citation**, as the dataset's readme asks:

  > Ohad Rozen, David Carmel, Avihai Mejer, Vitaly Mirkis and Yftah Ziser. 2021. *Answering Product-Questions by Utilizing Questions from Other Contextually Similar Products.* In Proceedings of NAACL-HLT 2021, pages 242–253. https://www.aclweb.org/anthology/2021.naacl-main.23

- **Not affiliated with Amazon.** This is an independent project. It is not sponsored or endorsed by Amazon, and product names and listings belong to their owners.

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
  - The label lets an answer cite where it came from, and lets evaluation measure which source helps.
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
  - The judge is an OpenAI model (`gpt-6-luna`) behind a small `Judge` interface. Feature 4 generates answers with the same affordable model, so its abstention scores use these retrieval labels (made before any answer existed) and its faithfulness is checked by a human rather than by the same model.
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

## Feature 4: Grounded generation

The model answers a shopper question **only from the 5 documents** hybrid search returns for that product. If they don't answer it, the shopper sees **"No answer yet."**, a fixed text written by the code, never by the model.

```
question ──► search_product (hybrid, top 5) ──► gpt-6-luna, strict JSON ──► guard ──┬─► answer [cited ids]
                                                {main_question_settled, status,     └─► "No answer yet."
                                                 answer, cited_doc_ids, yes_no}
```

Showcase product, LED mask B01MDK70V9:

```
$ python -m src.generation.run ask B01MDK70V9 "Is this covered by FSA?"
No answer yet.

$ python -m src.generation.run ask B01MDK70V9 "Is this FDA approved?"
There are different opinions: some answers state that the product is FDA approved, while others say they
do not think it is approved. Another answer says LED masks are FDA cleared rather than FDA approved.
[qa:Tx1QAEJ5BIP1PZG, qa:Tx2X82D6OFIIEML, qa:Tx20ZK7LD8JZYCL, qa:Tx36SDSFG9V5NUT]
yes/no: mixed

$ python -m src.generation.run ask B01MDK70V9 "How many LED lights are in the mask?"
The mask is described as having 150 LED lights. One answer gives a breakdown of 77 across the forehead
and 36 on each side of the face, which totals 149. [qa:TxBA5DGQOY7425, qa:Tx2P8SIVB1695CF]
```

### Key design decisions

- **Never invent.** The prompt allows only facts stated in the documents. Partial, hedged or merely related information is not an answer.
- **Decide first, then write.** The model's first JSON field is `main_question_settled`: do the documents settle the main thing asked? "Fits adults" doesn't settle "does it fit a child?". If not settled, the reply is "No answer yet.", whatever the model writes after it.
- **Conflicts are shown, not resolved.** When answers disagree, the reply says there are different opinions and gives each side; the yes/no label becomes `mixed`.
- **Plain answers.** 2–4 sentences, facts stated directly, without "the seller says" or "a buyer says".
- **A code guard after the model.** An answer that isn't settled, is empty, cites nothing, or cites a document the model wasn't given becomes "No answer yet.".
- **Cached per prompt version** (`data/generation/answers_v1.jsonl`), and regenerated if search returns different documents.

### How it is measured

- **Ground truth from feature 3, made before any answer existed:** a question is answerable *for the model* if one of its 5 documents was judged "answers it". Search misses (an answer exists, but not in the top 5) are counted against the system, not the model.

| | Answer in its 5 documents | No answer in its 5 documents |
|---|---|---|
| **Model answered** | correct answer | **false answer** (the worst error) |
| **"No answer yet."** | missed answer | correct abstention |

- **Targets, fixed before the first run:** false answers ≤ 5%, missed answers ≤ 15%, fake citations 0, invented details 0 (human check).
- **No overfitting:** the prompt is tuned only on the **dev** set (pilot questions of other products, 173). The **showcase** set (the LED mask's 27) is run once and checked by hand for invented details and missed conflicts. The **test** set (~4,100 other test questions) is run once at the end through the Batch API.
- **Cost:** about $0.002 per 10 answers at medium reasoning effort; the whole test set cost $0.38 through the Batch API, plus $0.69 to judge its documents.

### Results

**Prompt tuning on dev** (173 questions, at most 3 versions, each read by hand before the next):

| Prompt | Change | False answers | Missed answers | What reading the mistakes showed |
|---|---|---|---|---|
| v1 | rules above, low reasoning effort | 6.3% | 11.3% | details filled in beyond the documents |
| v2 | "answer whenever the documents support it" | 11.7% | 3.2% | hedged half-answers ("the documents don't say…") marked as answers |
| **v3** | decide `main_question_settled` first, code guard, medium effort | **5.4%** [2.5–11.3] | **14.5%** [7.8–25.3] | 4 of the 6 false answers were judge errors |

**Showcase, LED mask** (27 questions, run once with v3, every answer checked by hand):

| | Judge | Human check |
|---|---|---|
| Answers supported by their documents | 12 of 13 | **13 of 13** |
| "No answer yet." correct | 12 of 14 | **14 of 14** |
| Invented details / missed conflicts | n/a | **0 / 0** |

**Test** (4,129 questions, run once with v3, never used for tuning):

| | Answer in its 5 documents | No answer in its 5 documents |
|---|---|---|
| **Model answered** | 1,256 | 176 |
| **"No answer yet."** | 277 | 2,420 |

| Target | Judge's count | 95% interval | Limit | |
|---|---|---|---|---|
| False answers | 6.8% | 5.9–7.8% | 5% | ❌ |
| Missed answers | 18.1% | 16.2–20.1% | 15% | ❌ |
| Fake citations | 1 of 4,129 | | 0 | ❌ caught by the guard, never shown |

Yes/no accuracy against the dataset's labels: 86% (260 of 302 decided).

**How far to trust the test numbers.** They are the judge's count, and the judge is known to be too strict on implied answers (feature 3). Every time a person read its "mistakes", most were the judge's:

- Dev: 4 of 6 "false answers" were supported.
- Showcase: the human check found 0 errors where the judge counted 3.
- Test, 15 random "false" and 15 random "missed" read by the developer: about 4 and 6 were real.

Scaled up, that suggests about 2% false and 7–11% missed answers, inside the targets. That estimate is the developer's reading of 30 examples with the judge's labels visible, so a blind check followed.

**Blind human check** (60 test answers, 15 drawn from each cell of the matrix with `check sample --set test`, the judge's labels hidden, read by the developer with `check label`). `check report` weights each cell back to its size in the whole set:

| Judge's cell | Size | Checked | Judge was right |
|---|---|---|---|
| Correct answer | 1,256 | 15 | 15 of 15 |
| False answer | 176 | 15 | **1 of 15** |
| Missed answer | 277 | 15 | **4 of 15** |
| Correct abstention | 2,420 | 15 | 14 of 15 |

| Target | Judge's count | Human check, weighted (95% interval) | Limit | |
|---|---|---|---|---|
| False answers | 6.8% | **0.5%** [0.0–1.5] | 5% | ✅ |
| Missed answers | 18.1% | **14.2%** [2.5–29.5] | 15% | under the limit, not confirmed |
| Invented details | n/a | 1 of 30 answers read | 0 | ❌ |

- **False answers are well inside the limit.** 14 of the 15 answers the judge called false were supported by their documents. This confirms the judge is too strict, as the earlier readings suggested.
- **Missed answers are not settled.** The estimate is just under the limit, but the interval runs from 2.5% to 29.5%. Most of the width comes from one wrong "No answer yet." among the 15 read from the largest cell: each answer there stands for about 161 questions.
- **One answer invented a detail**, so the target of 0 is missed. Weighted to the whole set that is about 12 of the 1,432 answers given.
- **The intervals are too narrow on one side.** They come from resampling the verdicts inside each cell, so a cell where no error was found adds no uncertainty. With 0 errors in 15, an error rate of up to about 20% in that cell cannot be ruled out. A firm result would need more answers from the two large cells (roughly 150 in total).
- The check was read by the developer, not by an independent person.

**Real mistakes seen, left for the next version** (the test set is not used to change the prompt):

- Filling a gap with a plausible detail: "no filter pouch" taken from a spam link, "so the rest of the product isn't contaminated" added to a spatula answer.
- Too cautious on fit and age questions: "No answer yet." when a document said a 9-year-old wore it, or that it is "not sticky".

---

## Feature 5: Reranking

A **cross-encoder** reads the question and one document *together* and scores how well the document answers it. That is sharper than the embeddings, which encode question and document separately, but too slow to scan a whole product. So it re-scores only the hybrid top 20:

```
hybrid search (fast, rough) ──► top 20 candidates ──► cross-encoder re-scores each ──► new top k ──► answering model
```

**Result: the bigger reranker improves the top ranks, but it is not adopted.** It adds about half a second per answer while the answering model sees almost the same information, so plain hybrid stays. The reranker is in the code, switched off (`generation.rerank: null`).

### Key design decisions (fixed before the first run)

- **Two local models:** A = `BAAI/bge-reranker-base` (small, English), B = `BAAI/bge-reranker-v2-m3` (bigger, multilingual; the data has some Spanish questions). An OpenAI reranker was ruled out: a paid call per candidate, and the same model family that grades the results.
- **20 candidates.** That covers every document of the product for 70% of questions. 35% of questions are on products with 5 documents or fewer, where reranking can only change the order, never what the answering model sees.
- **Adopt a reranker only if its MRR@10 gain over hybrid is clearly above 0** (paired bootstrap: per-question difference, 95% interval above 0). B beats A only if its gain over A is also clear; otherwise A, which is faster.
- **Speed budget:** at most +0.5 s per question at the median and +1.0 s at p95, otherwise not adopted.
- **5 → 3 documents** only if the winner's Hit@3 is in line with hybrid's Hit@5 (95% intervals overlap).
- **Pilot chooses, test confirms once.** Same hybrid top-20 candidates for every system, judged with the feature 3 judge (618 new pairs, $0.05).

### Results

Pilot, 80 answerable questions (of 200), 95% intervals:

| System | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| Hybrid | 0.60 | 0.86 | 0.95 | 0.746 | 0.78 |
| + A, bge-reranker-base | 0.61 | 0.93 | 0.95 | 0.763 | 0.82 |
| + B, bge-reranker-v2-m3 | **0.70** | **0.94** | **0.96** | **0.823** | **0.87** |

| | MRR@10 gain over hybrid (paired) | Added time, median / p95 | Verdict |
|---|---|---|---|
| A | +0.017 [−0.041, +0.079] | 0.16 s / 0.32 s | not clearly better |
| B | +0.078 [+0.017, +0.136] | 0.45 s / 1.05 s | better, but over the p95 budget |

- **Recall@20 = 80 of 80:** every answerable question had an answer among the candidates, so the reranker's ceiling was never the limit.
- **Hit@5 barely moves** (0.95 → 0.96): hybrid already put an answer in the top 5 for 95% of answerable questions, and a reranker only re-orders the same candidates. The gain is at the top: Hit@1 0.60 → 0.70, mostly on products with 6–20 Q&A (MRR 0.67 → 0.83).
- 62 of 2,509 question-document inputs (2.5%) were longer than 512 tokens and were cut.

**End to end, question to finished answer** (40 dev questions, one at a time, the two setups alternating; prompt v3, gpt-6-luna):

| Per question | Hybrid, top 5 | B, top 20 → top 3 |
|---|---|---|
| Search | 0.03 s | 0.45 s |
| Answering model | 1.25 s | 1.22 s |
| **Total, median** | **1.29 s** | **1.80 s (+40%)** |
| Total, p95 | 2.64 s | 3.09 s |
| Input tokens | 1,191 | 1,093 (−8%) |

Sending 3 documents instead of 5 saves only 8% of input tokens: most of each request is the fixed instructions, and many products have fewer than 5 documents anyway. The answering time doesn't change.

**Decision: keep hybrid with 5 documents.** By the pre-set rules no reranker qualified: A isn't clearly better, B breaks the speed budget. The end-to-end timing confirms it: +0.5 s per answer for a sharper order of documents the model mostly sees anyway. With no winner, the test-set confirmation run was not needed.

When reranking would be worth revisiting: products with many more Q&A than this dataset (here the median product has 2 documents), faster hardware than a laptop, or a smaller first stage that sends fewer candidates.

---

## Feature 6: Agentic layer (considered, not built)

An **agent** lets the model choose its own steps: it picks a tool, reads the result and repeats until it is satisfied. A **workflow** runs fixed steps written in code, which is what this project does:

```
question ──► hybrid search (this product only) ──► top 5 documents ──► answering model ──► answer or "No answer yet."
```

**Decision: the pipeline stays a workflow.** No experiment was run for this feature. The decision rests on the numbers from features 2 to 5, which show an agent has very little left to fix here.

### Why an agent doesn't fit this problem

- **Search is already near its ceiling.** Hybrid search puts an answering document in the top 5 for 95% of answerable questions (76 of 80 in the pilot), and all 80 had one in the top 20. Searching again with a rewritten query could help 4 questions in 80 at most.
- **There is nothing to route between.** Answers come from one product only, and 70% of products have 3 documents or fewer. Choosing which source to search means little when the whole product often fits in one request.
- **Most questions have no answer in the data.** 59.5% of test questions are not answered by the product's own documents. On those an agent can only search again, find nothing, and take longer to reach "No answer yet.". Every extra attempt is also another chance of a false answer, and false answers are already the tightest target (feature 4).
- **The remaining errors are not search errors.** They come from the answering model on documents it already had (abstaining, or saying more than the documents do) and from a judge that is too strict. A loop of more searches fixes neither.
- **The cost is certain.** Each extra step is roughly one more model call on top of a 1.29 s median answer.

### What was considered

| Step | What it does | Why it was left out |
|---|---|---|
| Corrective retry | After an abstention, rewrite the question once and search again | At most 5% of answerable questions have an answer outside the top 5 |
| Query decomposition | Split a two-part question into sub-questions and search for each | Products are small enough that the top 5 usually covers both parts already |
| Source routing | Let the model choose between listing and Q&A documents | Hybrid search already ranks both together, and `doc_type` is there for citations |

Neither the size of the two-part-question group nor the split of missed answers into search misses and model errors was measured. That error analysis would be the first step if this is reopened.

When an agent would be worth revisiting: follow-up questions in a conversation (the question has to be rewritten using the chat history), questions that compare several products, or products with far more documents than these.

---

## Feature 7: Serving (API and demo page)

Until now the system ran as terminal commands: each one starts, loads everything, answers and stops. An **API** is a program that stays running and accepts requests over HTTP, so a web page (or any other program) can send a question and get the answer back. Each address it offers is an **endpoint**.

```
browser / client ──► POST /ask ──► hybrid search (this product) ──► top 5 ──► answering model ──► guard ──► JSON
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Ready to answer: indexes loaded and Qdrant reachable |
| `GET /products/featured` | The showcase products |
| `GET /products?query=` | Find a product by its listing (hybrid search over product documents) |
| `GET /products/{asin}` | Listing, existing Q&A and example questions |
| `POST /ask` | One grounded answer, or "No answer yet." |

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"asin": "B01MDK70V9", "question": "Do I need goggles?"}'
```

```json
{
  "status": "answered",
  "answer": "…",
  "yes_no": "no",
  "withdrawn_reason": null,
  "documents": [{"id": "qa:…", "doc_type": "qa", "text": "…", "cited": true}],
  "timing_ms": {"search": 30, "generation": 1250, "total": 1280},
  "cached": false,
  "model": "gpt-6-luna",
  "prompt_version": "v3"
}
```

Interactive documentation is generated at `/docs`.

### Key design decisions

- **Same pipeline as the evaluation.** `/ask` calls the same product-scoped search, prompt v3 and citation guard that features 2 to 5 measured, so the numbers above describe what the API serves.
- **Loaded once.** The embedding model, the BM25 index and the documents load when the server starts. Startup fails if the documents, the index and Qdrant don't match.
- **The whole answer at once, no streaming.** The guard runs after the model has finished and can turn an answer into "No answer yet.", so text can't be shown before that check. Answers are 2 to 4 sentences and take about 1.3 s.
- **All documents the model saw come back**, with the cited ones marked. On "No answer yet." the reader still sees what was searched.
- **A withdrawn answer says why, never what.** When the guard rejects an answer, `withdrawn_reason` gives the reason (`not_settled`, `empty_answer`, `no_citation`, `fake_citation`) and the rejected text is not returned.
- **One request, no shared state.** The model client was built for batches and kept running totals. Serving uses a single-question call that returns its own token counts, with a 20 s timeout and one retry.
- **Honest failures.** If the model doesn't respond the API returns 503. It never falls back to an unchecked answer.
- **Spending protection.** At most 10 questions a minute per visitor and 2,000 new answers a day for everyone together; both return 429. Repeated questions come from an in-memory cache (1,000 answers) and cost nothing.
- **Example questions are held-out customer questions.** For the featured products they come from the test split, so the index has never seen them.
- **One log line per question**, as JSON: product, question, status, timings, token counts. The visitor's address is not logged.

| Status | When |
|---|---|
| 404 | unknown product |
| 422 | question shorter than 3 or longer than 300 characters |
| 429 | visitor's rate limit, or the daily cap |
| 503 | the answering model did not respond |

### Limits

- The cache, the rate limit and the daily cap live in one process's memory. They reset on restart and would not be shared between several servers; that is where a shared store such as Redis would come in.
- The Docker image is about 2.5 GB, most of it PyTorch and its dependencies.
- Prompt injection and off-topic questions are not handled yet (feature 9), so the API is for local use until then.

### Demo page

A single page in React and TypeScript (`web/`), built with Vite. It calls the five endpoints above and adds nothing of its own: every answer, source and timing on screen comes from the API.

```
browser ──► page (Vite, port 5173) ──/api──► API (uvicorn, port 8000) ──► search + answering model
```

- **Pick a product:** the two showcase products as buttons, or search all 13,384 by listing.
- **Ask:** type a question or click one of the held-out customer questions.
- **Answer:** the text, a badge when it is a yes/no question (including "customers disagree"), the timings, and the cited documents in full. The other documents the model read are one click away.
- **"No answer yet.":** says the product's data doesn't answer the question and shows all the documents that were read. If the guard withdrew an answer, the reason is shown.
- **Errors** get a plain message: unknown product, question too short or long, too many questions, model not responding, server not reachable.
- **Footer:** not advice and can be wrong, the dataset licence and citation, not affiliated with Amazon, and what is logged.

While developing, Vite forwards `/api/...` to the API on port 8000, so the browser talks to one address. The page was checked by hand in the browser (answer, no answer, product search, light and dark); it has no automated tests yet.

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

# 8. Grounded generation (same OPENAI_API_KEY; Qdrant running)
.venv/bin/python -m src.generation.run ask B01MDK70V9 "Do I need goggles?"
.venv/bin/python -m src.generation.run generate --set dev       # tune the prompt on this set only
.venv/bin/python -m src.generation.run score --set dev
.venv/bin/python -m src.generation.run show --set dev --only false_answer
.venv/bin/python -m src.generation.run generate --set showcase  # once, with the final prompt
.venv/bin/python -m src.generation.check label --set showcase   # read each answer yourself
.venv/bin/python -m src.generation.run generate --set test --batch && .venv/bin/python -m src.generation.run collect
.venv/bin/python -m src.generation.run judge-context --set test --batch   # ground truth for the test set
.venv/bin/python -m src.evaluation.run collect && .venv/bin/python -m src.generation.run score --set test
.venv/bin/python -m src.generation.check sample --set test      # blind human check of 60 answers
.venv/bin/python -m src.generation.check label --set test && .venv/bin/python -m src.generation.check report --set test

# 9. Reranking comparison (downloads two cross-encoders, ~3 GB)
.venv/bin/python -m src.evaluation.run rank --pilot --rerank    # hybrid top 20, re-ordered by each reranker
.venv/bin/python -m src.evaluation.run judge --pilot --rerank   # only candidates nobody has judged yet
.venv/bin/python -m src.evaluation.run score --pilot --rerank   # paired gains, latency, the pre-set decision rules

# 10. API (needs Qdrant from step 4 and the index from step 5)
.venv/bin/python -m uvicorn src.api.app:app --port 8000        # http://localhost:8000/docs
docker compose up -d --build                                    # or: API and Qdrant together in Docker

# 11. Demo page (needs Node.js and the API from step 10)
npm install --prefix web
npm run dev --prefix web                                        # http://localhost:5173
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
├── config.yaml              # pipeline, retrieval, evaluation, generation and serving settings
├── docker-compose.yml       # Qdrant server and the API (localhost only)
├── Dockerfile               # API image: CPU-only PyTorch, embedding model baked in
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
│   ├── reranker.py          # cross-encoder rerankers (bge-reranker-base, bge-reranker-v2-m3)
│   ├── retriever.py         # bm25 / dense / hybrid modes, product-scoped search, optional reranking
│   └── build_index.py       # CLI: embed documents, build + save indexes and manifest
├── src/evaluation/
│   ├── pool.py              # run all modes, pool (question, document) pairs, stable pilot sample
│   ├── judge.py             # LLM relevance judge (OpenAI, live or Batch API) + judgment cache
│   ├── metrics.py           # Hit@k, MRR, nDCG, bootstrap and paired bootstrap CI, Cohen's kappa
│   ├── label.py             # CLI: human labels + agreement with the judge
│   └── run.py               # CLI: rank, judge, collect, score (--rerank: comparison + decision rules)
├── src/generation/
│   ├── generate.py          # prompt, strict JSON schema, citation guard, answer cache
│   ├── run.py               # CLI: generate, collect, judge-context, score, show, ask
│   └── check.py             # CLI: human check of answers; stratified test sample weighted back to the whole set
├── src/api/
│   ├── schemas.py           # request and response shapes
│   ├── service.py           # product lookup, ask flow, answer cache, rate limit, daily cap, request log
│   └── app.py               # FastAPI endpoints and error codes
├── web/                     # demo page: React + TypeScript + Vite
│   ├── src/api.ts           # typed calls to the API and error messages
│   ├── src/App.tsx          # page state: product, question, answer
│   └── src/components/      # product picker and panel, ask box, answer card, footer
├── tests/
│   ├── test_pipeline.py     # dedupe, product resolution, determinism, leakage
│   ├── test_retrieval.py    # modes, filters, product scope, RRF, stale-index check
│   ├── test_evaluation.py   # metrics, judgment cache, scoring, human sample (no API calls)
│   ├── test_generation.py   # citation guard, answer cache, abstention scoring, check screen (no API calls)
│   ├── test_api.py          # endpoints, guard, cache, limits, log line (fake model, no API calls)
│   └── test_rerank.py       # reorder ties, product scope, shared candidates, paired bootstrap, decision rules
└── data/                    # raw, processed, index and Qdrant storage (git-ignored)
```

## Tech stack

Python 3.12 · Pydantic · PyYAML · pytest · sentence-transformers (embeddings and cross-encoders) · Qdrant (Docker) · bm25s · OpenAI (relevance judge and answer generation) · FastAPI · uvicorn · Docker · React · TypeScript · Vite. More tools will be added with each feature.
