"""CLI: python -m src.evaluation.run {rank,judge,collect,score} [--pilot] [--rerank]

rank     run every mode on the test questions (product scope only) and save the rankings
judge    judge the (question, document) pairs not yet in the cache (--live, or --batch for large runs)
collect  download finished batches into the cache
score    answerable rate, then Hit@k, MRR, nDCG on answerable questions, with bootstrap confidence intervals

--rerank compares hybrid with each reranker over the same hybrid top-20 candidates: the pilot chooses,
the test questions (outside the pilot) confirm once. Score adds Recall@20, paired differences and latency.
"""
import argparse
import json
import logging
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.evaluation.judge import JudgeItem, JudgmentCache, OpenAIJudge, judge_missing, judgments_path, missing, PROMPT_VERSION
from src.evaluation.metrics import (
    group_by, hit_at_k, ndcg_at_k, paired_bootstrap, reciprocal_rank, summarize,
)
from src.evaluation.pool import (
    build_rankings, load_questions, pilot_questions, read_jsonl, write_jsonl,
)
from src.retrieval.reranker import load_reranker, order_by_scores
from src.retrieval.retriever import Retriever, file_sha256
from src.retrieval.store import DocumentStore

logger = logging.getLogger("evaluation")
METRICS = ("hit@1", "hit@3", "hit@5", "mrr@10", "ndcg@10")
BASELINE = "product/hybrid"


def _paths(cfg: Dict[str, Any], pilot: bool, rerank: bool = False) -> Dict[str, Path]:
    d = Path(cfg["dir"])
    tag = ("rerank_" if rerank else "") + ("pilot" if pilot else ("test" if rerank else "full"))
    return {
        "rankings": d / f"rankings_{tag}.jsonl",
        "results": d / f"results_{tag}.json",
        "judgments": judgments_path(d),
        "batches": d / "batches.json",
        "batch_input": d / "batch_inputs",
    }


def _questions(cfg: Dict[str, Any], pilot: bool, rerank: bool = False):
    questions = load_questions(Path(cfg["questions_path"]))
    pilot_set = pilot_questions(questions, cfg["pilot_questions"], cfg["seed"], cfg.get("pilot_include", []))
    if pilot:
        return pilot_set
    if rerank:
        in_pilot = {q.question_id for q in pilot_set}
        return [q for q in questions if q.question_id not in in_pilot]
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
        for docs in [*r["rankings"].values(), r.get("candidates", [])]:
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


def token_cost(prices: Dict[str, float], usage: Dict[str, int]) -> float:
    """USD for one usage record, from prices per 1M tokens."""
    return (usage.get("input_tokens", 0) / 1e6 * prices["input"]
            + usage.get("output_tokens", 0) / 1e6 * prices["output"])


def _cost(cfg: Dict[str, Any], usage: Dict[str, int], batch: bool) -> float:
    return token_cost(cfg["judge"]["price_per_million"]["batch" if batch else "standard"], usage)


def cmd_rank(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool) -> None:
    questions = _questions(cfg, pilot)
    retriever = Retriever.from_config(retrieval_cfg)
    start = time.time()
    rankings = build_rankings(retriever, questions, cfg["k"], cfg["modes"])
    write_jsonl(_paths(cfg, pilot)["rankings"], rankings)
    pairs = {(r["question_id"], d) for r in rankings for docs in r["rankings"].values() for d in docs}
    logger.info("Ranked %d questions in %.0fs: %d unique pairs to judge", len(rankings), time.time() - start, len(pairs))


def rerank_question(retriever: Retriever, rerankers: Dict[str, Any], q, k: int, candidates: int) -> Dict[str, Any]:
    """Hybrid top `candidates` once, then each reranker's order of those same candidates."""
    pool = retriever.search_product(q.question_text, q.asin, k=candidates, mode="hybrid")
    ids, texts = [d.id for d in pool], [d.text for d in pool]
    row = {"question_id": q.question_id, "asin": q.asin, "candidates": ids,
           "rankings": {BASELINE: ids[:k]}, "seconds": {}, "truncated": {}}
    for name, reranker in rerankers.items():
        before = reranker.truncated
        scores = reranker.score(q.question_text, texts)
        row["rankings"][f"{BASELINE}+{name}"] = order_by_scores(ids, scores, k)
        row["seconds"][name] = reranker.seconds[-1] if texts else 0.0
        row["truncated"][name] = reranker.truncated - before
    return row


def cmd_rank_rerank(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool) -> None:
    rr_cfg = retrieval_cfg["rerank"]
    questions = _questions(cfg, pilot, rerank=True)
    retriever = Retriever.from_config(retrieval_cfg)
    rerankers = {name: load_reranker(retrieval_cfg, name) for name in rr_cfg["models"]}
    for reranker in rerankers.values():
        reranker.score("warm up", ["first call loads weights onto the device"])
        reranker.seconds.clear()
    start = time.time()
    rows = [rerank_question(retriever, rerankers, q, cfg["k"], rr_cfg["candidates"]) for q in questions]
    write_jsonl(_paths(cfg, pilot, rerank=True)["rankings"], rows)
    pairs = {(r["question_id"], d) for r in rows for d in r["candidates"]}
    logger.info("Reranked %d questions in %.0fs: %d unique candidate pairs", len(rows), time.time() - start, len(pairs))


def cmd_judge(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool, batch: bool, limit: int,
              rerank: bool = False) -> None:
    paths = _paths(cfg, pilot, rerank)
    rankings = read_jsonl(paths["rankings"])
    if not rankings:
        raise SystemExit(f"No rankings at {paths['rankings']}. Run the 'rank' step first.")
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    cache = JudgmentCache(paths["judgments"])
    todo = missing(build_items(rankings, _questions(cfg, pilot, rerank), store), cache)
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
        for docs in [*r["rankings"].values(), r.get("candidates", [])]:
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
                "question_id": q.question_id,
                "question_type": q.question_type,
                "product_size": size_bucket(qa_per_asin[q.asin]),
                "first_hit_doc_type": doc_types[first] if first else "none",
                "hit@1": hit_at_k(labels, 1),
                "hit@3": hit_at_k(labels, 3),
                "hit@5": hit_at_k(labels, 5),
                "mrr@10": reciprocal_rank(labels, 10),
                "ndcg@10": ndcg_at_k(labels, list(pool.values()), 10),
            })

    systems = group_by(rows, lambda x: x["system"])
    n = len(rankings)
    with_candidates = [r for r in rankings if "candidates" in r]
    result: Dict[str, Any] = {
        "n_questions": n,
        "n_answerable": answerable,
        "unjudged_ranked_docs": unjudged,
        "answerable": answerable / n if n else 0.0,
        "overall": {s: summarize(rs, METRICS, n_resamples, seed) for s, rs in sorted(systems.items())},
        "slices": {},
    }
    if with_candidates:
        recall = [float(any(cache.label((r["question_id"], d)) == 2 for d in r["candidates"]))
                  for r in with_candidates]
        result["recall@candidates"] = {"k": max(len(r["candidates"]) for r in with_candidates),
                                       "answerable_questions": int(sum(recall)),
                                       "share_of_all_questions": sum(recall) / len(recall)}
    for field in ("question_type", "product_size"):
        result["slices"][field] = {
            s: {value: {"n": len(g), **{m: sum(x[m] for x in g) / len(g) for m in ("hit@1", "hit@5", "mrr@10")}}
                for value, g in sorted(group_by(rs, lambda x: x[field]).items())}
            for s, rs in sorted(systems.items())
        }
    result["first_hit_doc_type"] = {
        s: dict(Counter(x["first_hit_doc_type"] for x in rs)) for s, rs in sorted(systems.items())
    }
    result["rows"] = rows
    return result


def paired(rows: List[Dict], a: str, b: str, metric: str, n_resamples: int, seed: int) -> Dict[str, float]:
    """System b minus system a on the questions both were scored on."""
    va = {r["question_id"]: r[metric] for r in rows if r["system"] == a}
    vb = {r["question_id"]: r[metric] for r in rows if r["system"] == b}
    common = sorted(va.keys() & vb.keys())
    return paired_bootstrap([va[q] for q in common], [vb[q] for q in common], n_resamples, seed)


def latency(rankings: List[Dict], name: str) -> Dict[str, float]:
    s = sorted(r["seconds"][name] for r in rankings if name in r.get("seconds", {}))
    if not s:
        return {}
    return {"median": statistics.median(s), "p95": s[max(0, int(round(0.95 * len(s))) - 1)], "max": s[-1],
            "truncated_docs": sum(r["truncated"].get(name, 0) for r in rankings),
            "scored_docs": sum(len(r["candidates"]) for r in rankings)}


def rerank_decision(result: Dict[str, Any], rankings: List[Dict], rules: Dict[str, Any], names: List[str],
                    n_resamples: int, seed: int) -> Dict[str, Any]:
    """The rules fixed before the first run: adopt, A vs B, speed budget, and whether 3 documents are enough."""
    rows, metric, overall = result["rows"], rules["metric"], result["overall"]
    out: Dict[str, Any] = {"metric": metric, "rerankers": {}}
    for name in names:
        system = f"{BASELINE}+{name}"
        gain = paired(rows, BASELINE, system, metric, n_resamples, seed)
        lat = latency(rankings, name)
        out["rerankers"][name] = {
            "gain_vs_hybrid": gain,
            "better_than_hybrid": gain["ci_low"] > 0,
            "latency": lat,
            "within_budget": bool(lat) and lat["median"] <= rules["latency_median"] and lat["p95"] <= rules["latency_p95"],
        }
    better = [n for n in names if out["rerankers"][n]["better_than_hybrid"]]
    adopted = [n for n in better if out["rerankers"][n]["within_budget"]]
    out["blocked_by_budget"] = [n for n in better if n not in adopted]
    winner: Optional[str] = None
    if len(names) == 2 and len(adopted) == 2:
        first, second = names
        b_vs_a = paired(rows, f"{BASELINE}+{first}", f"{BASELINE}+{second}", metric, n_resamples, seed)
        out["second_vs_first"] = b_vs_a
        winner = second if b_vs_a["ci_low"] > 0 else first
    elif adopted:
        winner = adopted[0]
    out["winner"] = winner
    if winner:
        reranked = overall[f"{BASELINE}+{winner}"]["hit@3"]
        hybrid5 = overall[BASELINE]["hit@5"]
        out["three_documents_enough"] = reranked["ci_high"] >= hybrid5["ci_low"] and hybrid5["ci_high"] >= reranked["ci_low"]
    return out


def cmd_score(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], pilot: bool, rerank: bool = False) -> Dict[str, Any]:
    paths = _paths(cfg, pilot, rerank)
    rankings = read_jsonl(paths["rankings"])
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    cache = JudgmentCache(paths["judgments"])
    result = score(rankings, _questions(cfg, pilot, rerank), store, cache, cfg["bootstrap_resamples"], cfg["seed"])
    if rerank:
        rr = retrieval_cfg["rerank"]
        result["decision"] = rerank_decision(result, rankings, rr["rules"], list(rr["models"]),
                                             cfg["bootstrap_resamples"], cfg["seed"])
        result["models"] = rr["models"]
    result.pop("rows")
    result["judge"] = f"{cfg['judge']['model']}:{PROMPT_VERSION}"
    result["documents_sha256"] = file_sha256(Path(retrieval_cfg["documents_path"]))
    result["questions_sha256"] = file_sha256(Path(cfg["questions_path"]))
    paths["results"].write_text(json.dumps(result, indent=2))
    print_table(result)
    if rerank:
        print_decision(result)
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


def print_decision(result: Dict[str, Any]) -> None:
    if "recall@candidates" in result:
        r = result["recall@candidates"]
        print(f"\nRecall@{r['k']} (an answer among the candidates, the reranker's ceiling): "
              f"{r['answerable_questions']} of {result['n_answerable']} answerable questions")
    print("\nBy product size (number of Q&A), mean Hit@1 / Hit@5 / MRR@10:")
    for system, buckets in result["slices"]["product_size"].items():
        cells = "  ".join(f"{b} (n={v['n']}): {v['hit@1']:.2f}/{v['hit@5']:.2f}/{v['mrr@10']:.2f}"
                          for b, v in buckets.items())
        print(f"  {system:<26}{cells}")
    d = result["decision"]
    print(f"\nPaired {d['metric']} gain over hybrid, 95% interval, and added seconds per question:")
    for name, r in d["rerankers"].items():
        g, lat = r["gain_vs_hybrid"], r["latency"]
        print(f"  {name:<6} {g['diff']:+.3f} [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}] "
              f"{'better' if r['better_than_hybrid'] else 'not clearly better'};  "
              f"median {lat.get('median', 0):.2f}s, p95 {lat.get('p95', 0):.2f}s "
              f"{'within' if r['within_budget'] else 'OVER'} budget;  "
              f"{lat.get('truncated_docs', 0)} of {lat.get('scored_docs', 0)} inputs cut")
    if "second_vs_first" in d:
        g = d["second_vs_first"]
        print(f"  second vs first: {g['diff']:+.3f} [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}]")
    if d["blocked_by_budget"]:
        print(f"Better than hybrid but over the speed budget: {', '.join(d['blocked_by_budget'])}")
    print(f"Winner: {d['winner'] or 'none, keep hybrid'}")
    if d.get("winner"):
        print(f"Send 3 documents instead of 5: {'yes' if d['three_documents_enough'] else 'no, keep 5'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval evaluation with an LLM relevance judge.")
    parser.add_argument("step", choices=["rank", "judge", "collect", "score"])
    parser.add_argument("--pilot", action="store_true", help="use the small, stable pilot sample")
    parser.add_argument("--batch", action="store_true", help="judge through the Batch API instead of live calls")
    parser.add_argument("--limit", type=int, default=0, help="judge at most this many pairs")
    parser.add_argument("--rerank", action="store_true", help="compare hybrid with each configured reranker")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai", "sentence_transformers", "bm25s", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    full_cfg = yaml.safe_load(Path(args.config).read_text())
    cfg, retrieval_cfg = full_cfg["evaluation"], full_cfg["retrieval"]
    if args.step == "rank":
        (cmd_rank_rerank if args.rerank else cmd_rank)(cfg, retrieval_cfg, args.pilot)
    elif args.step == "judge":
        cmd_judge(cfg, retrieval_cfg, args.pilot, args.batch, args.limit, args.rerank)
    elif args.step == "collect":
        cmd_collect(cfg)
    else:
        cmd_score(cfg, retrieval_cfg, args.pilot, args.rerank)


if __name__ == "__main__":
    main()
