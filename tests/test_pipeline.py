import json
from pathlib import Path

import pytest

from src.pipeline.clean import clean_records, normalize_text
from src.pipeline.load import load_records
from src.pipeline.run import run_pipeline
from src.pipeline.split import split_questions


def _row(qid, asin, question, answers, qtype="yes-no", label="yes", **product):
    base = {
        "question_id": qid, "question_text": question, "asin": asin,
        "bullet_point1": "Soft cotton", "bullet_point2": "", "bullet_point3": "",
        "bullet_point4": "", "bullet_point5": "", "product_description": "A mask.",
        "brand_name": "Acme", "item_name": f"Mask {asin}",
        "question_type": qtype, "answer_aggregated": label,
        "answers": [{"answer_text": a} for a in answers],
    }
    base.update(product)
    return base


FIXTURE = [
    _row("q1", "A1", "Is it washable?", ["Yes"]),
    _row("q2", "A1", "  is it   WASHABLE? ", ["Yes, by hand", "yes"]),
    _row("q3", "A1", "Does it fit kids?", ["It fit my 8 year old"]),
    _row("q4", "A1", "What is it made of?", ["Cotton"], qtype="WH", label="N/A"),
    _row("q5", "A1", "Does it fog glasses?", ["A little"], label="neutral"),
    _row("q6", "A1", "Is it adjustable?", ["No"], label="no"),
    _row("q7", "A2", "Is it black?", ["Yes"], product_description=""),
    _row("q8", "A2", "How big is it?", ["Large"], qtype="WH", label="N/A",
         product_description="A big black mask with straps."),
    _row("q9", "A2", "Good for running?", ["Yes"]),
    _row("q10", "A3", "Does it smell?", ["No"], label="no"),
    _row("q11", "A3", "Any answer?", ["   ", ""]),
    {"question_id": "bad", "asin": "A3"},
]


@pytest.fixture
def raw_file(tmp_path: Path) -> Path:
    path = tmp_path / "raw.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in FIXTURE) + "\nnot json\n")
    return path


SPLIT = {"seed": 7, "test_fraction": 0.5, "min_questions_per_asin": 2}


def test_load_rejects_invalid_rows(raw_file):
    loaded = load_records(raw_file)
    assert len(loaded.records) == len(FIXTURE) - 1
    assert loaded.rejected == 2


def test_normalize_text():
    assert normalize_text("  a \n\t b  ") == "a b"
    assert normalize_text("ＡＢＣ") == "ABC"


def test_duplicates_merged_and_empty_answers_dropped(raw_file):
    cleaned = clean_records(load_records(raw_file).records)
    a1 = [q for q in cleaned.questions if q.asin == "A1"]
    washable = [q for q in a1 if "washable" in q.question_text.lower()]
    assert len(washable) == 1
    assert washable[0].question_id == "q1"
    assert washable[0].merged_ids == ["q2"]
    assert washable[0].answers == ["Yes", "Yes, by hand"]
    assert cleaned.stats.duplicates_merged == 1
    assert cleaned.stats.dropped_no_answers == 1
    assert all(q.question_id != "q11" for q in cleaned.questions)


def test_one_product_per_asin_most_complete_wins(raw_file):
    cleaned = clean_records(load_records(raw_file).records)
    assert set(cleaned.products) == {"A1", "A2", "A3"}
    assert cleaned.stats.inconsistent_asins == ["A2"]
    assert cleaned.products["A2"].description == "A big black mask with straps."


def test_split_is_deterministic_and_keeps_products_covered(raw_file):
    questions = clean_records(load_records(raw_file).records).questions
    first = split_questions(questions, seed=7, test_fraction=0.5, min_questions_per_asin=2)
    second = split_questions(questions, seed=7, test_fraction=0.5, min_questions_per_asin=2)
    assert [q.question_id for q in first[1]] == [q.question_id for q in second[1]]

    index_qs, test_qs = first
    assert test_qs, "fixture should produce some test questions"
    assert all(q.asin != "A3" for q in test_qs)
    index_asins = {q.asin for q in index_qs}
    assert {q.asin for q in test_qs} <= index_asins


def test_no_leakage_and_one_product_doc_per_asin(raw_file, tmp_path):
    out = tmp_path / "out"
    report = run_pipeline(raw_file, out, SPLIT)

    docs = [json.loads(l) for l in (out / "documents.jsonl").read_text().splitlines()]
    evals = [json.loads(l) for l in (out / "eval_questions.jsonl").read_text().splitlines()]
    assert evals

    product_asins = [d["asin"] for d in docs if d["doc_type"] == "product"]
    assert sorted(product_asins) == ["A1", "A2", "A3"]

    index_ids = {d["id"] for d in docs}
    index_text = "\n".join(d["text"].lower() for d in docs if d["doc_type"] == "qa")
    for e in evals:
        assert f"qa:{e['question_id']}" not in index_ids
        assert e["question_text"].lower() not in index_text

    assert report["documents"]["total"] == len(docs)
    assert report["split"]["test_questions"] == len(evals)
