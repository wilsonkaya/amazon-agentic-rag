"""CLI: python -m src.evaluation.label {label,agree} [--asin ASIN]

label  show (question, document) pairs one at a time and record your own 0/1/2 label
agree  compare your labels with the judge's: Cohen's kappa, confusion matrix, disagreements

Without --asin the sample is drawn from judged pairs, balanced by judge label.
With --asin it covers every pilot test question of that one product, judged yet or not, in its own files.
"""
import argparse
import json
import random
import re
import textwrap
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.evaluation.judge import JudgmentCache, judgments_path
from src.evaluation.metrics import cohen_kappa, confusion_matrix, kappa_ci
from src.evaluation.pool import load_questions, read_jsonl
from src.evaluation.run import product_titles
from src.retrieval.store import DocumentStore

LABELS = {"0": "not relevant", "1": "on topic, doesn't answer", "2": "answers the question"}
WIDTH = 100


def _wrap(text: str, indent: str, first: str = "") -> str:
    text = " ".join(text.split())
    return textwrap.fill(text, WIDTH, initial_indent=indent + first,
                         subsequent_indent=indent + " " * len(first))


def format_pair(position: str, title: str, question: str, doc) -> str:
    """One labeling screen: the question to grade on top, the search result below it."""
    lines = ["", "=" * WIDTH, f"PAIR {position}", "",
             "GRADE THIS QUESTION",
             _wrap(title, "  ", "Product:  "),
             _wrap(question, "  ", "Question: "), ""]
    if doc.doc_type == "qa":
        lines.append("SEARCH RESULT: a past Q&A of this product")
        old_q, *answers = re.split(r"\n(?=Answer: )", doc.text)
        lines.append(_wrap(old_q.removeprefix("Question: "), "  ", "Old question: "))
        lines.append(f"  Answers ({len(answers)}):")
        for i, a in enumerate(answers, start=1):
            lines.append(_wrap(a.removeprefix("Answer: "), "    ", f"{i}. "))
    else:
        lines.append("SEARCH RESULT: the product listing")
        lines += [_wrap(line, "  ") for line in doc.text[:1500].splitlines() if line.strip()]
    lines += ["-" * WIDTH,
              "Does the search result answer the question above?",
              "  0 = no, different topic   1 = same topic, but no answer   2 = yes, answers it"]
    return "\n".join(lines)


def choose_sample(cache: JudgmentCache, asin_of: Dict[str, str], doc_asin: Dict[str, str], n: int, seed: int,
                  pinned_asins: List[str], pinned_share: float = 0.2) -> List[Dict]:
    """Same-product pairs only. Pinned products first, then an equal number per judge label, so rare 2s are covered."""
    rng = random.Random(seed)
    rows = sorted((r for r in cache.data.values() if r["question_id"] in asin_of
                   and doc_asin.get(r["doc_id"]) == asin_of[r["question_id"]]),
                  key=lambda r: (r["question_id"], r["doc_id"]))
    pinned = [r for r in rows if asin_of.get(r["question_id"]) in set(pinned_asins)]
    rng.shuffle(pinned)
    sample = pinned[: int(n * pinned_share)]
    taken = {(r["question_id"], r["doc_id"]) for r in sample}
    by_label: Dict[int, List[Dict]] = {0: [], 1: [], 2: []}
    for r in rows:
        if (r["question_id"], r["doc_id"]) not in taken:
            by_label[r["label"]].append(r)
    for group in by_label.values():
        rng.shuffle(group)
    while len(sample) < n and any(by_label.values()):
        for label in (2, 1, 0):
            if by_label[label] and len(sample) < n:
                sample.append(by_label[label].pop())
    rng.shuffle(sample)
    return [{"question_id": r["question_id"], "doc_id": r["doc_id"]} for r in sample]


def product_sample(rankings: List[Dict], asin: str, per_question: int, seed: int) -> List[Dict]:
    """Per test question of one product: the hybrid top result plus random others from its pool."""
    rng = random.Random(seed)
    sample = []
    for r in sorted((r for r in rankings if r["asin"] == asin), key=lambda r: r["question_id"]):
        systems = r["rankings"]
        top = systems.get("product/hybrid") or next(iter(systems.values()))
        chosen = top[:1]
        rest = sorted({d for docs in systems.values() for d in docs} - set(chosen))
        rng.shuffle(rest)
        chosen += rest[: per_question - len(chosen)]
        sample += [{"question_id": r["question_id"], "doc_id": d} for d in chosen]
    rng.shuffle(sample)
    return sample


def _files(d: Path, asin: Optional[str]) -> Dict[str, Path]:
    tag = f"_{asin}" if asin else ""
    return {name: d / f"{name}{tag}.{ext}" for name, ext in
            (("human_sample", "jsonl"), ("human_labels", "jsonl"), ("human_labels_adjudicated", "jsonl"),
             ("agreement", "json"), ("agreement_adjudicated", "json"))}


def cmd_label(cfg: Dict, retrieval_cfg: Dict, n: int, asin: Optional[str], per_question: int) -> None:
    d = Path(cfg["dir"])
    files = _files(d, asin)
    sample_path, labels_path = files["human_sample"], files["human_labels"]
    questions = {q.question_id: q for q in load_questions(Path(cfg["questions_path"]))}
    cache = JudgmentCache(judgments_path(d))
    store = DocumentStore.load(retrieval_cfg["documents_path"])
    docs = {doc.id: doc for doc in store.docs}
    if not sample_path.exists():
        if asin:
            sample = product_sample(read_jsonl(d / "rankings_pilot.jsonl"), asin, per_question, cfg["seed"])
            if not sample:
                raise SystemExit(f"No pilot test questions for {asin}. Run: python -m src.evaluation.run rank --pilot")
        else:
            sample = choose_sample(cache, {k: q.asin for k, q in questions.items()},
                                   {k: v.asin for k, v in docs.items()}, n, cfg["seed"], cfg.get("pilot_include", []))
        sample_path.write_text("".join(json.dumps(s) + "\n" for s in sample))
    sample = read_jsonl(sample_path)
    done = {(r["question_id"], r["doc_id"]) for r in read_jsonl(labels_path)}

    titles = product_titles(store)
    todo = [s for s in sample if (s["question_id"], s["doc_id"]) not in done]
    print(f"{len(done)} labeled, {len(todo)} to go. Keys: 0 / 1 / 2, s = skip, q = quit.")
    for i, s in enumerate(todo, start=1):
        q, doc = questions[s["question_id"]], docs[s["doc_id"]]
        print(format_pair(f"{len(done) + i} of {len(sample)}", titles.get(q.asin, q.asin), q.question_text, doc))
        while True:
            answer = input("Your label [0/1/2/s/q]: ").strip().lower()
            if answer in LABELS or answer in ("s", "q"):
                break
        if answer == "q":
            break
        if answer == "s":
            continue
        with open(labels_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"question_id": s["question_id"], "doc_id": s["doc_id"], "label": int(answer)}) + "\n")
    print(f"\nSaved to {labels_path}. Run: python -m src.evaluation.label agree{f' --asin {asin}' if asin else ''}")


def agreement(human: List[Dict], cache: JudgmentCache) -> Dict:
    pairs = [(r["label"], cache.label((r["question_id"], r["doc_id"]))) for r in human]
    pairs = [(h, j) for h, j in pairs if j is not None]
    h, j = [p[0] for p in pairs], [p[1] for p in pairs]
    hb, jb = [int(x == 2) for x in h], [int(x == 2) for x in j]
    return {
        "n": len(pairs),
        "exact_agreement": sum(a == b for a, b in pairs) / len(pairs),
        "kappa_3class": cohen_kappa(h, j),
        "kappa_3class_ci": kappa_ci(h, j),
        "kappa_answers": cohen_kappa(hb, jb),
        "kappa_answers_ci": kappa_ci(hb, jb),
        "confusion_human_rows_judge_cols": confusion_matrix(h, j),
    }


def cmd_agree(cfg: Dict, asin: Optional[str], adjudicated: bool = False) -> None:
    d = Path(cfg["dir"])
    files = _files(d, asin)
    suffix = "_adjudicated" if adjudicated else ""
    human = read_jsonl(files["human_labels" + suffix])
    if not human:
        raise SystemExit("No human labels yet. Run: python -m src.evaluation.label label"
                         + (f" --asin {asin}" if asin else ""))
    cache = JudgmentCache(judgments_path(d))
    if not any(cache.label((r["question_id"], r["doc_id"])) is not None for r in human):
        raise SystemExit("None of these pairs is judged yet. Run: python -m src.evaluation.run judge --pilot")
    result = agreement(human, cache)
    files["agreement" + suffix].write_text(json.dumps(result, indent=2))
    print(f"{result['n']} pairs, exact agreement {result['exact_agreement']:.0%}")
    print(f"kappa (0/1/2):          {result['kappa_3class']:.2f}  95% CI {result['kappa_3class_ci'][0]:.2f}-{result['kappa_3class_ci'][1]:.2f}")
    print(f"kappa (answers vs not): {result['kappa_answers']:.2f}  95% CI {result['kappa_answers_ci'][0]:.2f}-{result['kappa_answers_ci'][1]:.2f}")
    print("\nconfusion (rows = you, columns = judge):")
    print("      judge0 judge1 judge2")
    for label, row in zip("012", result["confusion_human_rows_judge_cols"]):
        print(f"you{label}" + "".join(f"{x:>7}" for x in row))
    questions = {q.question_id: q for q in load_questions(Path(cfg["questions_path"]))}
    print("\nDisagreements:")
    for r in human:
        judged = cache.data.get((r["question_id"], r["doc_id"]))
        if judged and judged["label"] != r["label"]:
            print(f"- you {r['label']} / judge {judged['label']} | {questions[r['question_id']].question_text[:70]}"
                  f" | {r['doc_id']}\n    judge: {judged['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human labels to check the relevance judge.")
    parser.add_argument("step", choices=["label", "agree"])
    parser.add_argument("-n", type=int, default=50, help="sample size (first run only)")
    parser.add_argument("--asin", help="label one product's pilot test questions instead")
    parser.add_argument("--per-question", type=int, default=2, help="pairs per question with --asin")
    parser.add_argument("--adjudicated", action="store_true",
                        help="agree: use the labels corrected after reviewing disagreements")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    full_cfg = yaml.safe_load(Path(args.config).read_text())
    if args.step == "label":
        cmd_label(full_cfg["evaluation"], full_cfg["retrieval"], args.n, args.asin, args.per_question)
    else:
        cmd_agree(full_cfg["evaluation"], args.asin, args.adjudicated)


if __name__ == "__main__":
    main()
