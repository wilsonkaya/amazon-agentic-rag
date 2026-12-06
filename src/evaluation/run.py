"""CLI: python -m src.evaluation.run {rank,judge,collect,score} [--pilot]

rank     run every mode on the test questions (product scope only) and save the rankings
judge    judge the (question, document) pairs not yet in the cache (--live, or --batch for large runs)
collect  download finished batches into the cache
score    answerable rate, then Hit@k, MRR, nDCG on answerable questions, with bootstrap confidence intervals
"""
import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import yaml

from src.evaluation.judge import JudgeItem, JudgmentCache, OpenAIJudge, judge_missing, judgments_path, missing, PROMPT_VERSION
from src.evaluation.metrics import (
    group_by, hit_at_k, ndcg_at_k, reciprocal_rank, summarize,
)
from src.evaluation.pool import (
    build_rankings, load_questions, pilot_questions, read_jsonl, write_jsonl,
)
from src.retrieval.retriever import Retriever, file_sha256
from src.retrieval.store import DocumentStore

logger = logging.getLogger("evaluation")
METRICS = ("hit@1", "hit@5", "mrr@10", "ndcg@10")


def _paths(cfg: Dict[str, Any], pilot: bool) -> Dict[str, Path]:
    d = Path(cfg["dir"])
    tag = "pilot" if pilot else "full"
    return {
        "rankings": d / f"rankings_{tag}.jsonl",
        "results": d / f"results_{tag}.json",
        "judgments": judgments_path(d),
        "batches": d / "batches.json",
        "batch_input": d / "batch_inputs",
    }


def _questions(cfg: Dict[str, Any], pilot: bool):
    questions = load_questions(Path(cfg["questions_path"]))
    if pilot:
        questions = pilot_questions(questions, cfg["pilot_questions"], cfg["seed"], cfg.get("pilot_include", []))
    return questions


def product_titles(store: DocumentStore) -> Dict[str, str]:
    return {d.asin: d.text.split("\n", 1)[0].removeprefix("Product: ") for d in store.docs if d.doc_type == "product"}


def build_items(rankings: List[Dict], questions, store: DocumentStore) -> List[JudgeItem]:
    by_id = {q.question_id: q for q in questions}
    doc_index = {d.id: i for i, d in enumerate(store.docs)}
    titles = product_titles(store)
    items, seen = [], set()
    for r in rankings:
        q = by_id[r["question_id"]]
        for docs in r["rankings"].values():
            for doc_id in docs:
                if (q.question_id, doc_id) in seen:
                    continue
                seen.add((q.question_id, doc_id))
                doc = store[doc_index[doc_id]]
                items.append(JudgeItem(
                    question_id=q.question_id, doc_id=doc_id, question=q.question_text,
                    product=titles.get(q.asin, q.asin), document=doc.text,
                ))
    return items


def _judge(cfg: Dict[str, Any]) -> OpenAIJudge:
    j = cfg["judge"]
    return OpenAIJudge(j["model"], j.get("reasoning_effort"), j["max_output_tokens"], j.get("workers", 8))


def _cost(cfg: Dict[str, Any], usage: Dict[str, int], batch: bool) -> float:
    prices = cfg["judge"]["price_per_million"]["batch" if batch else "standard"]
    return usage["input_tokens"] / 1e6 * prices["input"] + usage["output_tokens"] / 1e6 * prices["output"]


def cmd_rank(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool) -> None:
    questions = _questions(cfg, pilot)
    retriever = Retriever.from_config(retrieval_cfg)
    start = time.time()
    rankings = build_rankings(retriever, questions, cfg["k"], cfg["modes"])
    write_jsonl(_paths(cfg, pilot)["rankings"], rankings)
    pairs = {(r["question_id"], d) for r in rankings for docs in r["rankings"].values() for d in docs}
    logger.info("Ranked %d questions in %.0fs: %d unique pairs to judge", len(rankings), time.time() - start, len(pairs))


def cmd_judge(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool, batch: bool, limit: int) -> None:
    paths = _paths(cfg, pilot)
    rankings = read_jsonl(paths["rankings"])
    if not rankings:
        raise SystemExit(f"No rankings at {paths['rankings']}. Run the 'rank' step first.")
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    cache = JudgmentCache(paths["judgments"])
    todo = missing(build_items(rankings, _questions(cfg, pilot), store), cache)
    if limit:
        todo = todo[:limit]
    logger.info("%d pairs to judge (%d already cached)", len(todo), len(cache))
    if not todo:
        return
    judge = _judge(cfg)
    if not batch:
        start = time.time()
        stored = judge_missing(judge, todo, cache)
        logger.info("Judged %d pairs in %.0fs, %d errors. Tokens in/out: %d/%d, cost ≈ $%.3f",
                    stored, time.time() - start, len(judge.errors), judge.usage["input_tokens"],
                    judge.usage["output_tokens"], _cost(cfg, judge.usage, batch=False))
        for key, error in list(judge.errors.items())[:5]:
            logger.warning("%s: %s", key, error)
        return

    batches = json.loads(paths["batches"].read_text()) if paths["batches"].exists() else []
    size = cfg["judge"]["batch_size"]
    for start in range(0, len(todo), size):
        chunk = todo[start:start + size]
        path = paths["batch_input"] / f"batch_{int(time.time())}_{start // size}.jsonl"
        batch_id = judge.submit_batch(chunk, path)
        batches.append({"id": batch_id, "n": len(chunk), "collected": False, "created": int(time.time())})
        logger.info("Submitted batch %s with %d requests", batch_id, len(chunk))
    paths["batches"].write_text(json.dumps(batches, indent=2))


def cmd_collect(cfg: Dict[str, Any]) -> None:
    paths = _paths(cfg, pilot=False)
    if not paths["batches"].exists():
        raise SystemExit("No batches submitted.")
    batches = json.loads(paths["batches"].read_text())
    judge = _judge(cfg)
    cache = JudgmentCache(paths["judgments"])
    for b in batches:
        if b["collected"]:
            continue
        status = judge.batch_status(b["id"])
        counts = status.request_counts
        logger.info("Batch %s: %s (%s/%s done, %s failed)", b["id"], status.status,
                    counts.completed, counts.total, counts.failed)
        if status.status not in ("completed", "expired", "cancelled", "failed"):
            continue
        results, errors = judge.collect_batch(b["id"])
        cache.add(results, judge.name)
        b.update(collected=True, judged=len(results), errors=len(errors), status=status.status)
        logger.info("Stored %d judgments, %d errors (rerun 'judge' to retry them)", len(results), len(errors))
    paths["batches"].write_text(json.dumps(batches, indent=2))
    if judge.usage["input_tokens"]:
        logger.info("Tokens in/out: %d/%d, cost ≈ $%.3f", judge.usage["input_tokens"],
                    judge.usage["output_tokens"], _cost(cfg, judge.usage, batch=True))


def size_bucket(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 5:
        return "2-5"
    if n <= 20:
        return "6-20"
    return "21+"


def score(rankings: List[Dict], questions, store: DocumentStore, cache: JudgmentCache,
          n_resamples: int, seed: int) -> Dict[str, Any]:
    by_id = {q.question_id: q for q in questions}
    qa_per_asin = Counter(d.asin for d in store.docs if d.doc_type == "qa")
    doc_types = {d.id: d.doc_type for d in store.docs}
    rows: List[Dict[str, Any]] = []
    unjudged = 0
    answerable = 0
    for r in rankings:
        q = by_id[r["question_id"]]
        pool: Dict[str, int] = {}
        for docs in r["rankings"].values():
            for d in docs:
                label = cache.label((q.question_id, d))
                if label is None:
                    unjudged += 1
                pool[d] = label or 0
        if not any(v == 2 for v in pool.values()):
            continue
        answerable += 1
        for system, docs in r["rankings"].items():
            labels = [pool[d] for d in docs]
            first = next((d for d, label in zip(docs, labels) if label == 2), None)
            rows.append({
                "system": system,
                "question_type": q.question_type,
                "product_size": size_bucket(qa_per_asin[q.asin]),
                "first_hit_doc_type": doc_types[first] if first else "none",
                "hit@1": hit_at_k(labels, 1),
                "hit@5": hit_at_k(labels, 5),
                "mrr@10": reciprocal_rank(labels, 10),
                "ndcg@10": ndcg_at_k(labels, list(pool.values()), 10),
            })

    systems = group_by(rows, lambda x: x["system"])
    n = len(rankings)
    result: Dict[str, Any] = {
        "n_questions": n,
        "n_answerable": answerable,
        "unjudged_ranked_docs": unjudged,
        "answerable": answerable / n if n else 0.0,
        "overall": {s: summarize(rs, METRICS, n_resamples, seed) for s, rs in sorted(systems.items())},
        "slices": {},
    }
    for field in ("question_type", "product_size"):
        result["slices"][field] = {
            s: {value: {"n": len(g), "hit@5": sum(x["hit@5"] for x in g) / len(g)}
                for value, g in sorted(group_by(rs, lambda x: x[field]).items())}
            for s, rs in sorted(systems.items())
        }
    result["first_hit_doc_type"] = {
        s: dict(Counter(x["first_hit_doc_type"] for x in rs)) for s, rs in sorted(systems.items())
    }
    return result


def cmd_score(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool) -> Dict[str, Any]:
    paths = _paths(cfg, pilot)
    rankings = read_jsonl(paths["rankings"])
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    cache = JudgmentCache(paths["judgments"])
    result = score(rankings, _questions(cfg, pilot), store, cache, cfg["bootstrap_resamples"], cfg["seed"])
    result["judge"] = f"{cfg['judge']['model']}:{PROMPT_VERSION}"
    result["documents_sha256"] = file_sha256(Path(retrieval_cfg["documents_path"]))
    result["questions_sha256"] = file_sha256(Path(cfg["questions_path"]))
    paths["results"].write_text(json.dumps(result, indent=2))
    print_table(result)
    return result


def print_table(result: Dict[str, Any]) -> None:
    print(f"\n{result['n_questions']} questions, {result['unjudged_ranked_docs']} unjudged ranked docs")
    print(f"answerable from the product's own data: {result['answerable']:.1%} "
          "(the rest should be left for the seller or other buyers)")
    print(f"metrics below are over the {result['n_answerable']} answerable questions")
    print(f"\n{'system':<18}" + "".join(f"{m:>22}" for m in METRICS))
    for system, metrics in result["overall"].items():
        cells = "".join(
            f"{m['mean']:>8.3f} [{m['ci_low']:.3f}-{m['ci_high']:.3f}]" for m in (metrics[x] for x in METRICS)
        )
        print(f"{system:<18}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval evaluation with an LLM relevance judge.")
    parser.add_argument("step", choices=["rank", "judge", "collect", "score"])
    parser.add_argument("--pilot", action="store_true", help="use the small, stable pilot sample")
    parser.add_argument("--batch", action="store_true", help="judge through the Batch API instead of live calls")
    parser.add_argument("--limit", type=int, default=0, help="judge at most this many pairs")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai", "sentence_transformers", "bm25s"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    full_cfg = yaml.safe_load(Path(args.config).read_text())
    cfg, retrieval_cfg = full_cfg["evaluation"], full_cfg["retrieval"]
    if args.step == "rank":
        cmd_rank(cfg, retrieval_cfg, args.pilot)
    elif args.step == "judge":
        cmd_judge(cfg, retrieval_cfg, args.pilot, args.batch, args.limit)
    elif args.step == "collect":
        cmd_collect(cfg)
    else:
        cmd_score(cfg, retrieval_cfg, args.pilot)


if __name__ == "__main__":
    main()
