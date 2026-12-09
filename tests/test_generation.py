import json

from src.evaluation.judge import parse_response_body
from src.generation.check import estimate, format_answer, judge_agreement, stratified_sample, summarize
from src.generation.generate import (
    ABSTAIN, AnswerCache, AnswerItem, GeneratedAnswer, display, finalize,
)
from src.generation.run import score
from src.pipeline.models import EvalQuestion

CONTEXT = ["qa:1", "qa:2", "product:P"]


def _raw(status="answered", answer="Twenty minutes, 3 to 5 times a week.", cited=("qa:1",), yes_no="not_yes_no",
         settled=True):
    return GeneratedAnswer(main_question_settled=settled, status=status, answer=answer, cited_doc_ids=list(cited),
                           yes_no=yes_no)


def test_finalize_guards_turn_bad_answers_into_no_answer_yet():
    assert finalize(_raw(), CONTEXT) == ("answered", None)
    assert finalize(_raw(status="not_answered", answer=""), CONTEXT) == ("not_answered", None)
    assert finalize(_raw(settled=False), CONTEXT) == ("not_answered", "not_settled")
    assert finalize(_raw(answer="  "), CONTEXT) == ("not_answered", "empty_answer")
    assert finalize(_raw(cited=()), CONTEXT) == ("not_answered", "no_citation")
    assert finalize(_raw(cited=("qa:1", "qa:999")), CONTEXT) == ("not_answered", "fake_citation")


def test_display_uses_fixed_text_when_not_answered():
    assert display({"final_status": "not_answered", "answer": "made up", "cited_doc_ids": []}) == ABSTAIN
    assert display({"final_status": "answered", "answer": "Yes.", "cited_doc_ids": ["qa:1", "qa:2"]}) \
        == "Yes. [qa:1, qa:2]"


def test_prompt_holds_documents_and_rules():
    item = AnswerItem(question_id="q1", product="LED mask", question="Do I need goggles?",
                      docs=[("qa:1", "Question: goggles?\nAnswer: no")])
    prompt = item.prompt()
    assert '<doc id="qa:1">' in prompt and "Do I need goggles?" in prompt
    assert "different opinions" in prompt and "2 to 4 sentences" in prompt and "main_question_settled" in prompt
    assert item.key == ("q1", "answer") and item.context_ids == ["qa:1"]


def test_response_parsing():
    body = {"output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(
        {"main_question_settled": True, "status": "answered", "answer": "Yes.", "cited_doc_ids": ["qa:1"],
         "yes_no": "mixed"})}]}]}
    assert parse_response_body(body, GeneratedAnswer).yes_no == "mixed"


def test_cache_records_final_status_and_detects_new_context(tmp_path):
    cache = AnswerCache(tmp_path / "answers.jsonl")
    cache.add({("q1", "answer"): _raw(cited=("qa:9",))}, {"q1": CONTEXT}, "fake")
    reloaded = AnswerCache(tmp_path / "answers.jsonl")
    assert reloaded.data["q1"]["final_status"] == "not_answered"
    assert reloaded.data["q1"]["guard"] == "fake_citation"
    same = AnswerItem(question_id="q1", product="", question="", docs=[(d, "") for d in CONTEXT])
    changed = AnswerItem(question_id="q1", product="", question="", docs=[("qa:1", "")])
    assert reloaded.is_current(same) and not reloaded.is_current(changed)


def _q(qid, qtype="WH", gold="N/A"):
    return EvalQuestion(question_id=qid, asin="P", question_text="?", question_type=qtype,
                        answer_aggregated=gold, gold_answers=["x"])


def _rec(qid, answered, context=("a", "b"), yes_no="not_yes_no", guard=None):
    return {"question_id": qid, "context_ids": list(context), "final_status": "answered" if answered else "not_answered",
            "yes_no": yes_no, "guard": guard}


def test_score_confusion_targets_and_yes_no():
    labels = {("q1", "a"): 2, ("q1", "b"): 0,      # answerable, answered -> correct
              ("q2", "a"): 2, ("q2", "b"): 1,      # answerable, abstained -> missed
              ("q3", "a"): 0, ("q3", "b"): 1,      # not answerable, answered -> false answer
              ("q4", "a"): 0, ("q4", "b"): 0,      # not answerable, abstained -> correct
              ("q5", "a"): 0}                      # q5 'b' unjudged -> unknown
    questions = [_q("q1", "yes-no", "yes"), _q("q2"), _q("q3"), _q("q4"), _q("q5"), _q("q6")]
    records = {"q1": _rec("q1", True, yes_no="yes"), "q2": _rec("q2", False), "q3": _rec("q3", True),
               "q4": _rec("q4", False, guard="fake_citation"), "q5": _rec("q5", True)}
    pools = {"q4": {"a", "b", "z"}}
    labels[("q4", "z")] = 2
    result = score(records, questions, lambda q, d: labels.get((q, d)), pools,
                   {"false_answer_rate": 0.05, "missed_answer_rate": 0.15, "fake_citations": 0})
    c = result["confusion"]
    assert (c["correct_answer"], c["missed_answer"], c["false_answer"], c["correct_abstention"]) == (1, 1, 1, 1)
    assert c["unjudged_context"] == 1 and c["not_generated"] == 1
    assert result["false_answer_rate"] == 0.5 and result["missed_answer_rate"] == 0.5
    assert result["fake_citations"] == 1 and not result["targets"]["fake_citations"]["pass"]
    assert result["mistakes"] == {"false_answer": ["q3"], "missed_answer": ["q2"]}
    assert result["yes_no"]["correct"] == 1 and result["yes_no"]["accuracy"] == 1.0
    assert result["system"]["answerable_in_data"] == 1 and result["system"]["retrieval_misses"] == 1


def test_human_check_screen_and_summary():
    record = {"context_ids": ["qa:1"], "final_status": "answered", "answer": "Green light.",
              "cited_doc_ids": ["qa:1"], "yes_no": "not_yes_no"}
    screen = format_answer("1 of 2", "LED mask", "Best colour for sun spots?", record,
                           {"qa:1": "Question: sun spots?\nAnswer: green"})
    assert "[qa:1]" in screen and "Green light. [qa:1]" in screen and "i = invented" in screen
    summary = summarize([{"verdict": "supported"}, {"verdict": "invented"}, {"verdict": "right_abstention"}])
    assert summary["answered_checked"] == 2 and not summary["invented_target_met"]


def test_stratified_sample_is_fixed_and_balanced():
    cells = {f"a{i}": "correct_answer" for i in range(50)}
    cells.update({f"f{i}": "false_answer" for i in range(3)})
    cells.update({f"c{i}": "correct_abstention" for i in range(40)})
    picked = stratified_sample(cells, per_cell=5, seed=1)
    assert picked == stratified_sample(cells, per_cell=5, seed=1)
    counts = {c: sum(1 for _, x in picked if x == c) for c in set(cells.values())}
    assert counts == {"correct_answer": 5, "false_answer": 3, "correct_abstention": 5}


def test_estimate_weights_cells_by_size():
    sizes = {"correct_answer": 900, "false_answer": 100, "missed_answer": 100, "correct_abstention": 900}
    by_cell = {"correct_answer": ["supported"] * 4, "false_answer": ["invented", "supported", "supported", "supported"],
               "missed_answer": ["missed_answer", "right_abstention"], "correct_abstention": ["right_abstention"] * 4}
    rates = estimate(sizes, by_cell, reps=200)
    assert abs(rates["false_answer_rate"]["value"] - 25 / (25 + 950)) < 1e-9
    assert abs(rates["missed_answer_rate"]["value"] - 50 / (975 + 50)) < 1e-9
    assert rates["false_answer_rate"]["low"] <= rates["false_answer_rate"]["value"] <= rates["false_answer_rate"]["high"]
    agree = judge_agreement(by_cell)
    assert agree["false_answer"] == (1, 4) and agree["missed_answer"] == (1, 2)
