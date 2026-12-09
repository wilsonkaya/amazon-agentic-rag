"""CLI: python -m src.generation.check {sample,label,report} [--set showcase]

sample  test set only: draw a fixed random sample, the same number from each cell of the judge's matrix
label   read each generated answer next to the documents the model saw and record a verdict (judge labels hidden)
report  count the verdicts: invented details (target 0), missed conflicts, wrong "No answer yet."
        For the test sample, weight each cell by its size to estimate the human rates for the whole set.
"""
import argparse
import json
import random
import textwrap
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from src.evaluation.judge import JudgmentCache, judgments_path
from src.evaluation.pool import read_jsonl
from src.evaluation.run import product_titles
from src.generation.generate import PROMPT_VERSION, AnswerCache, answers_path, display, run_tag
from src.generation.run import _truth, judge_cell, question_set
from src.retrieval.store import DocumentStore

WIDTH = 100
ANSWERED = {"s": "supported", "i": "invented", "c": "missed_conflict"}
ABSTAINED = {"a": "right_abstention", "m": "missed_answer"}
CELLS = ("correct_answer", "false_answer", "missed_answer", "correct_abstention")


def _wrap(text: str, indent: str, first: str = "") -> str:
    return textwrap.fill(" ".join(text.split()), WIDTH, initial_indent=indent + first,
                         subsequent_indent=indent + " " * len(first))


def format_answer(position: str, product: str, question: str, record: Dict, docs: Dict[str, str]) -> str:
    lines = ["", "=" * WIDTH, f"ANSWER {position}", "",
             _wrap(product, "  ", "Product:  "), _wrap(question, "  ", "Question: "), "",
             "DOCUMENTS THE MODEL SAW"]
    for doc_id in record["context_ids"]:
        lines.append(f"  [{doc_id}]")
        lines += [_wrap(line, "    ") for line in docs[doc_id].splitlines() if line.strip()]
    lines += ["", "GENERATED", _wrap(display(record), "  ")]
    if record["final_status"] == "answered" and record["yes_no"] != "not_yes_no":
        lines.append(f"  yes/no: {record['yes_no']}")
    lines.append("-" * WIDTH)
    if record["final_status"] == "answered":
        lines.append("  s = supported by the documents   i = invented something   c = missed a conflict")
    else:
        lines.append("  a = right, the documents don't answer it   m = wrong, the documents do answer it")
    return "\n".join(lines)


def _check_path(gen_dir: Path, name: str, tag: str = PROMPT_VERSION) -> Path:
    return gen_dir / f"human_check_{name}_{tag}.jsonl"


def _sample_path(gen_dir: Path, name: str, tag: str = PROMPT_VERSION) -> Path:
    return gen_dir / f"human_sample_{name}_{tag}.json"


def stratified_sample(cells: Dict[str, str], per_cell: int, seed: int) -> List[Tuple[str, str]]:
    """The same number of questions from each judge cell, shuffled so the cell can't be guessed from the order."""
    rng = random.Random(seed)
    picked = []
    for cell in CELLS:
        ids = sorted(q for q, c in cells.items() if c == cell)
        picked += [(q, cell) for q in rng.sample(ids, min(per_cell, len(ids)))]
    rng.shuffle(picked)
    return picked


def cmd_sample(cfg: Dict, eval_cfg: Dict, name: str, per_cell: int) -> None:
    gen_dir = Path(cfg["dir"])
    out = _sample_path(gen_dir, name, run_tag(cfg))
    if out.exists():
        raise SystemExit(f"{out} already exists: the sample is fixed once drawn.")
    cache = AnswerCache(answers_path(gen_dir, run_tag(cfg)))
    judgments = JudgmentCache(judgments_path(Path(eval_cfg["dir"])))
    cells = {}
    for q in question_set(eval_cfg, name):
        r = cache.data.get(q.question_id)
        if r:
            truth = _truth(r["context_ids"], lambda d: judgments.label((q.question_id, d)))
            cells[q.question_id] = judge_cell(r["final_status"] == "answered", truth)
    picked = stratified_sample(cells, per_cell, eval_cfg["seed"])
    sizes = {c: sum(1 for x in cells.values() if x == c) for c in CELLS}
    out.write_text(json.dumps({"seed": eval_cfg["seed"], "per_cell": per_cell, "cell_sizes": sizes,
                               "questions": [{"question_id": q, "judge_cell": c} for q, c in picked]}, indent=2))
    print(f"Sampled {len(picked)} answers ({per_cell} per judge cell) from {sum(sizes.values())}: {sizes}")
    print(f"Saved to {out}. Run: python -m src.generation.check label --set {name}")


def cmd_label(cfg: Dict, eval_cfg: Dict, retrieval_cfg: Dict, name: str) -> None:
    gen_dir = Path(cfg["dir"])
    cache = AnswerCache(answers_path(gen_dir, run_tag(cfg)))
    out = _check_path(gen_dir, name, run_tag(cfg))
    done = {r["question_id"] for r in read_jsonl(out)}
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    docs, titles = {d.id: d.text for d in store.docs}, product_titles(store)
    questions = [q for q in question_set(eval_cfg, name) if q.question_id in cache.data]
    sample = _sample_path(gen_dir, name, run_tag(cfg))
    if name == "test":
        if not sample.exists():
            raise SystemExit("The test set is checked on a sample. Run first: python -m src.generation.check sample --set test")
        order = [x["question_id"] for x in json.loads(sample.read_text())["questions"]]
        by_id = {q.question_id: q for q in questions}
        questions = [by_id[qid] for qid in order]
    todo = [q for q in questions if q.question_id not in done]
    print(f"{len(done)} checked, {len(todo)} to go. Keys as shown, x = skip, q = quit.")
    for i, q in enumerate(todo, start=1):
        record = cache.data[q.question_id]
        print(format_answer(f"{len(done) + i} of {len(questions)}", titles.get(q.asin, q.asin),
                            q.question_text, record, docs))
        keys = ANSWERED if record["final_status"] == "answered" else ABSTAINED
        while True:
            key = input(f"Your verdict [{'/'.join(keys)}/x/q]: ").strip().lower()
            if key in keys or key in ("x", "q"):
                break
        if key == "q":
            break
        if key == "x":
            continue
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"question_id": q.question_id, "verdict": keys[key]}) + "\n")
    print(f"\nSaved to {out}. Run: python -m src.generation.check report --set {name}")


def summarize(verdicts: List[Dict]) -> Dict:
    counts = Counter(v["verdict"] for v in verdicts)
    answered = sum(counts[v] for v in ANSWERED.values())
    return {"n": len(verdicts), **counts, "answered_checked": answered,
            "invented_target_met": counts["invented"] == 0}


HUMAN_SAYS_JUDGE_RIGHT = {"correct_answer": ("supported", "missed_conflict"), "false_answer": ("invented",),
                          "missed_answer": ("missed_answer",), "correct_abstention": ("right_abstention",)}


def _weighted_rates(sizes: Dict[str, int], by_cell: Dict[str, List[str]]) -> Dict[str, Optional[float]]:
    est = Counter()
    for cell, verdicts in by_cell.items():
        if verdicts:
            for v, n in Counter(verdicts).items():
                est[v] += sizes[cell] * n / len(verdicts)
    unanswerable = est["invented"] + est["right_abstention"]
    answerable = est["supported"] + est["missed_conflict"] + est["missed_answer"]
    return {"false_answer_rate": est["invented"] / unanswerable if unanswerable else None,
            "missed_answer_rate": est["missed_answer"] / answerable if answerable else None}


def estimate(sizes: Dict[str, int], by_cell: Dict[str, List[str]], reps: int = 2000,
             seed: int = 0) -> Dict[str, Dict[str, Optional[float]]]:
    """Human false/missed rates for the whole set: each cell's verdict shares times the cell's size,
    with a 95% interval from resampling the verdicts inside each cell (stratified bootstrap)."""
    point = _weighted_rates(sizes, by_cell)
    rng = random.Random(seed)
    draws = {k: [] for k in point}
    for _ in range(reps):
        resampled = {c: [rng.choice(v) for _ in v] for c, v in by_cell.items() if v}
        for k, x in _weighted_rates(sizes, resampled).items():
            if x is not None:
                draws[k].append(x)
    out = {}
    for k, x in point.items():
        d = sorted(draws[k])
        out[k] = {"value": x, "low": d[int(0.025 * len(d))] if d else None, "high": d[int(0.975 * len(d)) - 1] if d else None}
    return out


def judge_agreement(by_cell: Dict[str, List[str]]) -> Dict[str, Tuple[int, int]]:
    return {c: (sum(v in HUMAN_SAYS_JUDGE_RIGHT[c] for v in vs), len(vs)) for c, vs in by_cell.items()}


def _report_sample(gen_dir: Path, name: str, verdicts: List[Dict], cfg: Dict) -> Dict:
    targets = cfg["targets"]
    sample = json.loads(_sample_path(gen_dir, name, run_tag(cfg)).read_text())
    cell_of = {x["question_id"]: x["judge_cell"] for x in sample["questions"]}
    by_cell = {c: [v["verdict"] for v in verdicts if cell_of.get(v["question_id"]) == c] for c in CELLS}
    rates = estimate(sample["cell_sizes"], by_cell)
    agree = judge_agreement(by_cell)
    print("Judge cell             size  checked  judge right (by your verdict)")
    for c in CELLS:
        right, n = agree[c]
        print(f"  {c:<20} {sample['cell_sizes'][c]:>5}  {n:>7}  {right}/{n}")
    print("Your verdicts weighted to the whole set (95% interval):")
    for k, r in rates.items():
        limit = targets.get(k)
        verdict = "" if r["value"] is None or limit is None else ("PASS" if r["value"] <= limit else "FAIL")
        span = "" if r["low"] is None else f"  [{r['low']:.1%}–{r['high']:.1%}]"
        value = "n/a" if r["value"] is None else f"{r['value']:.1%}"
        print(f"  {k:<20} {value}{span}  (limit {limit}) {verdict}")
    return {"weighted": rates, "judge_agreement": {c: {"right": a, "checked": n} for c, (a, n) in agree.items()},
            "cell_sizes": sample["cell_sizes"]}


def cmd_report(cfg: Dict, name: str) -> None:
    gen_dir = Path(cfg["dir"])
    verdicts = read_jsonl(_check_path(gen_dir, name, run_tag(cfg)))
    if not verdicts:
        raise SystemExit(f"No verdicts yet. Run: python -m src.generation.check label --set {name}")
    result = summarize(verdicts)
    sampled = _sample_path(gen_dir, name, run_tag(cfg)).exists()
    target = "" if sampled else f" (target 0: {'PASS' if result['invented_target_met'] else 'FAIL'})"
    print(f"{result['n']} answers checked ({run_tag(cfg)}, set {name})")
    print(f"  answered: {result['answered_checked']}  supported {result.get('supported', 0)}, "
          f"invented {result.get('invented', 0)}{target}, missed conflict {result.get('missed_conflict', 0)}")
    print(f"  'No answer yet.': right {result.get('right_abstention', 0)}, wrong {result.get('missed_answer', 0)}")
    if sampled:
        print()
        result.update(_report_sample(gen_dir, name, verdicts, cfg))
    (gen_dir / f"human_check_{name}_{run_tag(cfg)}_summary.json").write_text(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Human check of generated answers.")
    parser.add_argument("step", choices=["sample", "label", "report"])
    parser.add_argument("--set", choices=["dev", "showcase", "test"], default="showcase")
    parser.add_argument("--per-cell", type=int, default=15, help="sample: answers drawn from each judge cell")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    full = yaml.safe_load(Path(args.config).read_text())
    if args.step == "sample":
        cmd_sample(full["generation"], full["evaluation"], args.set, args.per_cell)
    elif args.step == "label":
        cmd_label(full["generation"], full["evaluation"], full["retrieval"], args.set)
    else:
        cmd_report(full["generation"], args.set)


if __name__ == "__main__":
    main()
