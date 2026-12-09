"""CLI: python -m src.generation.run {generate,collect,judge-context,score,show,ask}

generate  answer a question set (dev / showcase / test) that isn't cached yet (--batch for large sets)
collect   download finished batches into the answer cache
judge-context  relevance-judge the documents the model saw where feature 3 hasn't (needed for the test set)
score     abstention confusion matrix, guard counts, yes/no accuracy, pass/fail against the targets
show      print answers with their documents, optionally only the mistakes, to read before changing the prompt
ask       answer one question about one product: ask B01MDK70V9 "Do I need goggles?"

Question sets: dev = pilot questions of other products (tune the prompt here), showcase = the pinned product's
pilot questions (held out, checked by hand once), test = every test question outside the pilot (run once).
"""
import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

import yaml

from src.evaluation.judge import JudgeItem, JudgmentCache, judge_missing, judgments_path, missing
from src.evaluation.pool import load_questions, pilot_questions, read_jsonl
from src.evaluation.run import _cost, _judge, product_titles
from src.generation.generate import (
    PROMPT_VERSION, AnswerCache, AnswerItem, answers_path, display, finalize, make_generator, run_tag,
)
from src.pipeline.models import EvalQuestion
from src.retrieval.reranker import Reranker, load_reranker
from src.retrieval.retriever import Retriever
from src.retrieval.store import DocumentStore

logger = logging.getLogger("generation")
SETS = ("dev", "showcase", "test")


def question_set(eval_cfg: Dict[str, Any], name: str) -> List[EvalQuestion]:
    questions = load_questions(Path(eval_cfg["questions_path"]))
    pinned = set(eval_cfg.get("pilot_include", []))
    pilot = pilot_questions(questions, eval_cfg["pilot_questions"], eval_cfg["seed"], list(pinned))
    if name == "dev":
        return [q for q in pilot if q.asin not in pinned]
    if name == "showcase":
        return [q for q in pilot if q.asin in pinned]
    if name == "test":
        in_pilot = {q.question_id for q in pilot}
        return [q for q in questions if q.question_id not in in_pilot]
    raise ValueError(f"Unknown set: {name}")


def build_item(retriever: Retriever, titles: Dict[str, str], asin: str, question_id: str, question: str,
               k: int, mode: str, reranker: Optional[Reranker] = None, candidates: int = 20) -> AnswerItem:
    docs = retriever.search_product(question, asin, k=k, mode=mode, reranker=reranker, candidates=candidates)
    return AnswerItem(question_id=question_id, product=titles.get(asin, asin), question=question,
                      docs=[(d.id, d.text) for d in docs])


def _search(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any]):
    retriever = Retriever.from_config(retrieval_cfg)
    reranker = load_reranker(retrieval_cfg, cfg["rerank"]) if cfg.get("rerank") else None
    return retriever, reranker, retrieval_cfg.get("rerank", {}).get("candidates", 20)


def _items(cfg: Dict[str, Any], retrieval_cfg: Dict[str, Any], questions: List[EvalQuestion]) -> List[AnswerItem]:
    retriever, reranker, candidates = _search(cfg, retrieval_cfg)
    titles = product_titles(retriever.store)
    return [build_item(retriever, titles, q.asin, q.question_id, q.question_text, cfg["k"], cfg["mode"],
                       reranker, candidates)
            for q in questions]


def cmd_generate(cfg, eval_cfg, retrieval_cfg, name: str, batch: bool, limit: int) -> None:
    gen_dir = Path(cfg["dir"])
    cache = AnswerCache(answers_path(gen_dir, run_tag(cfg)))
    items = [i for i in _items(cfg, retrieval_cfg, question_set(eval_cfg, name)) if not cache.is_current(i)]
    if limit:
        items = items[:limit]
    logger.info("Set %s, prompt %s: %d questions to answer (%d cached)", name, PROMPT_VERSION, len(items), len(cache))
    if not items:
        return
    gen = make_generator(cfg)
    contexts = {i.question_id: i.context_ids for i in items}
    if not batch:
        start = time.time()
        results = gen.judge(items)
        cache.add(results, contexts, gen.name)
        logger.info("Answered %d in %.0fs, %d errors. Tokens in/out: %d/%d, cost ≈ $%.3f", len(results),
                    time.time() - start, len(gen.errors), gen.usage["input_tokens"], gen.usage["output_tokens"],
                    _cost(eval_cfg, gen.usage, batch=False))
        for key, error in list(gen.errors.items())[:5]:
            logger.warning("%s: %s", key[0], error)
        return
    batches_file = gen_dir / "batches.json"
    batches = json.loads(batches_file.read_text()) if batches_file.exists() else []
    path = gen_dir / "batch_inputs" / f"answers_{run_tag(cfg)}_{int(time.time())}.jsonl"
    batch_id = gen.submit_batch(items, path)
    batches.append({"id": batch_id, "n": len(items), "prompt": PROMPT_VERSION, "tag": run_tag(cfg), "collected": False,
                    "created": int(time.time()), "contexts": contexts})
    batches_file.write_text(json.dumps(batches))
    logger.info("Submitted batch %s with %d requests", batch_id, len(items))


def cmd_collect(cfg, eval_cfg) -> None:
    gen_dir = Path(cfg["dir"])
    batches_file = gen_dir / "batches.json"
    if not batches_file.exists():
        raise SystemExit("No batches submitted.")
    batches = json.loads(batches_file.read_text())
    gen = make_generator(cfg)
    for b in batches:
        if b["collected"]:
            continue
        if b.get("tag", b["prompt"]) != run_tag(cfg):
            logger.warning("Batch %s is for %s, current setup is %s: skipped", b["id"], b.get("tag", b["prompt"]),
                           run_tag(cfg))
            continue
        status = gen.batch_status(b["id"])
        logger.info("Batch %s: %s (%s/%s done)", b["id"], status.status,
                    status.request_counts.completed, status.request_counts.total)
        if status.status not in ("completed", "expired", "cancelled", "failed"):
            continue
        results, errors = gen.collect_batch(b["id"])
        AnswerCache(answers_path(gen_dir, run_tag(cfg))).add(results, b["contexts"], gen.name)
        b.update(collected=True, answered=len(results), errors=len(errors), status=status.status)
        logger.info("Stored %d answers, %d errors (rerun 'generate' to retry them)", len(results), len(errors))
    batches_file.write_text(json.dumps(batches))
    if gen.usage["input_tokens"]:
        logger.info("Tokens in/out: %d/%d, cost ≈ $%.3f", gen.usage["input_tokens"], gen.usage["output_tokens"],
                    _cost(eval_cfg, gen.usage, batch=True))


def _truth(doc_ids, label: Callable) -> Optional[bool]:
    """True if a document answers the question, False if none does, None if unknown (unjudged documents)."""
    labels = [label(d) for d in doc_ids]
    if any(x == 2 for x in labels):
        return True
    if any(x is None for x in labels):
        return None
    return False


def judge_cell(answered: bool, truth: Optional[bool]) -> str:
    """Where one answer lands in the judge's abstention confusion matrix."""
    if truth is None:
        return "unjudged_context"
    if truth:
        return "correct_answer" if answered else "missed_answer"
    return "false_answer" if answered else "correct_abstention"


def _rate(n: int, d: int) -> Optional[float]:
    return n / d if d else None


def score(records: Dict[str, Dict], questions: List[EvalQuestion], label: Callable[[str, str], Optional[int]],
          pools: Optional[Dict[str, Set[str]]], targets: Dict[str, float]) -> Dict[str, Any]:
    cells = Counter()
    lists: Dict[str, List[str]] = {"false_answer": [], "missed_answer": []}
    guards = Counter()
    system = Counter()
    yes_no = Counter()
    for q in questions:
        r = records.get(q.question_id)
        if not r:
            cells["not_generated"] += 1
            continue
        answered = r["final_status"] == "answered"
        if r["guard"]:
            guards[r["guard"]] += 1
        truth = _truth(r["context_ids"], lambda d: label(q.question_id, d))
        cell = judge_cell(answered, truth)
        cells[cell] += 1
        if cell in lists:
            lists[cell].append(q.question_id)

        if pools is not None and q.question_id in pools:
            in_data = _truth(pools[q.question_id] | set(r["context_ids"]), lambda d: label(q.question_id, d))
            if in_data:
                system["answerable_in_data"] += 1
                system["answered_of_those"] += answered and bool(truth)
                system["retrieval_misses"] += not truth

        if q.question_type == "yes-no" and q.answer_aggregated in ("yes", "no"):
            yes_no["with_gold_label"] += 1
            if answered:
                pred = r["yes_no"]
                yes_no[f"answered_{pred}"] += 1
                if pred in ("yes", "no"):
                    yes_no["decided"] += 1
                    yes_no["correct"] += pred == q.answer_aggregated

    answerable = cells["correct_answer"] + cells["missed_answer"]
    unanswerable = cells["false_answer"] + cells["correct_abstention"]
    rates = {
        "false_answer_rate": _rate(cells["false_answer"], unanswerable),
        "missed_answer_rate": _rate(cells["missed_answer"], answerable),
        "fake_citations": guards["fake_citation"],
    }
    result = {
        "prompt": PROMPT_VERSION,
        "n_questions": len(questions),
        "answered": sum(1 for q in questions if records.get(q.question_id, {}).get("final_status") == "answered"),
        "confusion": dict(cells),
        **rates,
        "targets": {name: {"value": rates[name], "limit": limit,
                           "pass": rates[name] is not None and rates[name] <= limit}
                    for name, limit in targets.items()},
        "guards": dict(guards),
        "yes_no": {**yes_no, "accuracy": _rate(yes_no["correct"], yes_no["decided"])},
        "mistakes": lists,
    }
    if pools is not None:
        result["system"] = {**system, "shopper_answer_rate": _rate(system["answered_of_those"],
                                                                     system["answerable_in_data"])}
    return result


def _pools(eval_cfg) -> Dict[str, Set[str]]:
    rankings = read_jsonl(Path(eval_cfg["dir"]) / "rankings_pilot.jsonl")
    return {r["question_id"]: {d for docs in r["rankings"].values() for d in docs} for r in rankings}


def cmd_score(cfg, eval_cfg, name: str) -> Dict[str, Any]:
    cache = AnswerCache(answers_path(Path(cfg["dir"]), run_tag(cfg)))
    judgments = JudgmentCache(judgments_path(Path(eval_cfg["dir"])))
    questions = question_set(eval_cfg, name)
    pools = _pools(eval_cfg) if name != "test" else None
    result = score(cache.data, questions, lambda qid, d: judgments.label((qid, d)), pools, cfg["targets"])
    result["set"] = name
    out = Path(cfg["dir"]) / f"results_{name}_{run_tag(cfg)}.json"
    out.write_text(json.dumps(result, indent=2))
    print_result(result)
    return result


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def print_result(r: Dict[str, Any]) -> None:
    c = r["confusion"]
    print(f"\nSet {r['set']}, prompt {r['prompt']}: {r['n_questions']} questions, {r['answered']} answered")
    print("                         answer in its 5 docs   no answer in its 5 docs")
    print(f"  model answered         {c.get('correct_answer', 0):>10} correct      {c.get('false_answer', 0):>10} FALSE ANSWER")
    print(f"  model: No answer yet.  {c.get('missed_answer', 0):>10} missed       {c.get('correct_abstention', 0):>10} correct")
    for key in ("unjudged_context", "not_generated"):
        if c.get(key):
            print(f"  {key}: {c[key]}")
    print("\nTargets:")
    for name, t in r["targets"].items():
        value = t["value"] if name == "fake_citations" else _pct(t["value"])
        print(f"  {name:<20} {value!s:>7}  (limit {t['limit']})  {'PASS' if t['pass'] else 'FAIL'}")
    if r["guards"]:
        print(f"Turned into 'No answer yet.' by the code: {r['guards']}")
    yn = r["yes_no"]
    print(f"Yes/no: {yn.get('correct', 0)}/{yn.get('decided', 0)} correct ({_pct(yn['accuracy'])}), "
          f"mixed {yn.get('answered_mixed', 0)}, unclear {yn.get('answered_unclear', 0)}, "
          f"{yn.get('with_gold_label', 0)} questions with a yes/no label")
    if "system" in r:
        s = r["system"]
        print(f"System: {s.get('answerable_in_data', 0)} answerable in the data, "
              f"answered {_pct(s['shopper_answer_rate'])}, retrieval misses {s.get('retrieval_misses', 0)}")


def cmd_judge_context(cfg, eval_cfg, retrieval_cfg, name: str, batch: bool) -> None:
    """Relevance-judge the documents the model saw, where feature 3 hasn't (the test set): the ground truth."""
    cache = AnswerCache(answers_path(Path(cfg["dir"]), run_tag(cfg)))
    judgments = JudgmentCache(judgments_path(Path(eval_cfg["dir"])))
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    docs, titles = {d.id: d for d in store.docs}, product_titles(store)
    items = []
    for q in question_set(eval_cfg, name):
        r = cache.data.get(q.question_id)
        for d in (r["context_ids"] if r else []):
            items.append(JudgeItem(question_id=q.question_id, doc_id=d, question=q.question_text,
                                   product=titles.get(q.asin, q.asin), document=docs[d].text))
    todo = missing(items, judgments)
    logger.info("%d context documents to judge (%d already judged)", len(todo), len(items) - len(todo))
    if not todo:
        return
    judge = _judge(eval_cfg)
    if not batch:
        stored = judge_missing(judge, todo, judgments)
        logger.info("Judged %d, %d errors, cost ≈ $%.3f", stored, len(judge.errors), _cost(eval_cfg, judge.usage, False))
        return
    eval_dir = Path(eval_cfg["dir"])
    batches_file = eval_dir / "batches.json"
    batches = json.loads(batches_file.read_text()) if batches_file.exists() else []
    batch_id = judge.submit_batch(todo, eval_dir / "batch_inputs" / f"context_{name}_{int(time.time())}.jsonl")
    batches.append({"id": batch_id, "n": len(todo), "collected": False, "created": int(time.time())})
    batches_file.write_text(json.dumps(batches, indent=2))
    logger.info("Submitted batch %s. Collect with: python -m src.evaluation.run collect", batch_id)


def cmd_show(cfg, eval_cfg, retrieval_cfg, name: str, only: Optional[str]) -> None:
    cache = AnswerCache(answers_path(Path(cfg["dir"]), run_tag(cfg)))
    results_file = Path(cfg["dir"]) / f"results_{name}_{run_tag(cfg)}.json"
    wanted = None
    if only:
        if not results_file.exists():
            raise SystemExit(f"Run: python -m src.generation.run score --set {name}")
        wanted = set(json.loads(results_file.read_text())["mistakes"][only])
    judgments = JudgmentCache(judgments_path(Path(eval_cfg["dir"])))
    docs = {d.id: d for d in DocumentStore.load(retrieval_cfg["documents_path"]).docs}
    for q in question_set(eval_cfg, name):
        r = cache.data.get(q.question_id)
        if not r or (wanted is not None and q.question_id not in wanted):
            continue
        print("\n" + "=" * 100)
        print(f"{q.question_id} | {q.asin} | {q.question_text}")
        print(f"ANSWER: {display(r)}" + (f"   (guard: {r['guard']})" if r["guard"] else ""))
        for d in r["context_ids"]:
            label = judgments.label((q.question_id, d))
            print(f"  [{d}] judge={label} | {' '.join(docs[d].text.split())[:300]}")


def cmd_ask(cfg, retrieval_cfg, asin: str, question: str) -> None:
    retriever, reranker, candidates = _search(cfg, retrieval_cfg)
    item = build_item(retriever, product_titles(retriever.store), asin, "ask", question, cfg["k"], cfg["mode"],
                      reranker, candidates)
    if not item.docs:
        print(f"No documents for {asin}.")
        return
    gen = make_generator(cfg)
    result = gen.judge([item])
    if not result:
        raise SystemExit(f"Generation failed: {gen.errors}")
    raw = result[item.key]
    status, guard = finalize(raw, item.context_ids)
    print(display({**raw.model_dump(), "final_status": status}))
    if raw.yes_no != "not_yes_no" and status == "answered":
        print(f"yes/no: {raw.yes_no}")
    if guard:
        print(f"(turned into 'No answer yet.': {guard})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded answers from the product's own documents.")
    parser.add_argument("step", choices=["generate", "collect", "judge-context", "score", "show", "ask"])
    parser.add_argument("args", nargs="*", help="ask: ASIN QUESTION")
    parser.add_argument("--set", choices=SETS, default="dev")
    parser.add_argument("--batch", action="store_true", help="use the Batch API (generate, judge-context)")
    parser.add_argument("--limit", type=int, default=0, help="generate at most this many answers")
    parser.add_argument("--only", choices=["false_answer", "missed_answer"], help="show: only these mistakes")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai", "sentence_transformers", "bm25s", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    full = yaml.safe_load(Path(args.config).read_text())
    cfg, eval_cfg, retrieval_cfg = full["generation"], full["evaluation"], full["retrieval"]
    if args.step == "generate":
        cmd_generate(cfg, eval_cfg, retrieval_cfg, args.set, args.batch, args.limit)
    elif args.step == "collect":
        cmd_collect(cfg, eval_cfg)
    elif args.step == "judge-context":
        cmd_judge_context(cfg, eval_cfg, retrieval_cfg, args.set, args.batch)
    elif args.step == "score":
        cmd_score(cfg, eval_cfg, args.set)
    elif args.step == "show":
        cmd_show(cfg, eval_cfg, retrieval_cfg, args.set, args.only)
    else:
        if len(args.args) != 2:
            parser.error('ask needs ASIN and QUESTION, e.g. ask B01MDK70V9 "Do I need goggles?"')
        cmd_ask(cfg, retrieval_cfg, args.args[0], args.args[1])


if __name__ == "__main__":
    main()
