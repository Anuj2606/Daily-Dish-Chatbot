"""The evaluation plumbing for LLM verification, exercised with a fake verifier (no API, no cost)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_verifier as ev  # noqa: E402
from answer_verifier import Verdict  # noqa: E402
from eval_harness import (  # noqa: E402
    FaqQuery,
    QueryResult,
    needs_verification,
    verified_outcome,
    verified_outcomes,
    verifier_diagnostics,
)

MIN_COS, MIN_MARGIN = 0.43, 0.06


def result(query, relevant, top3, kind=None):
    q = FaqQuery(query, frozenset(relevant), kind or ("paraphrase" if relevant else "unanswerable"), "dev")
    return QueryResult(q, [i for i, _ in top3], top3[0][1], top3)


# FAQ numbers are 1-based in `relevant`, indices 0-based in `top3`
CLEAR_RIGHT = result("clear right", {1}, [(0, 0.80), (1, 0.40), (2, 0.30)])
CLEAR_WRONG = result("clear wrong", {2}, [(0, 0.80), (1, 0.40), (2, 0.30)])    # right FAQ is runner-up
CLOSE_CALL = result("close call", {2}, [(0, 0.60), (1, 0.58), (2, 0.30)])       # retrieval would clarify
UNANSWERABLE = result("unanswerable but similar", set(), [(0, 0.70), (1, 0.30), (2, 0.20)])
WEAK = result("weak", {1}, [(0, 0.35), (1, 0.30), (2, 0.20)])
VERY_WEAK = result("very weak", {1}, [(0, 0.20), (1, 0.10), (2, 0.05)])


def test_floor_decides_who_reaches_the_api():
    assert needs_verification(CLEAR_RIGHT, 0.43) and not needs_verification(WEAK, 0.43)
    assert needs_verification(WEAK, 0.30) and not needs_verification(VERY_WEAK, 0.30)


@pytest.mark.parametrize("res, verdict, floor, expected", [
    (CLEAR_RIGHT, Verdict(True, 1), 0.43, "correct_answer"),
    (CLEAR_RIGHT, Verdict(True, 0), 0.43, "missed"),                 # verifier regression
    (CLEAR_WRONG, Verdict(True, 2), 0.43, "correct_answer"),         # rescue
    (CLEAR_WRONG, Verdict(True, 1), 0.43, "wrong_answer"),
    (CLOSE_CALL, Verdict(True, 2), 0.43, "correct_answer"),          # resolves a clarify
    (UNANSWERABLE, Verdict(True, 0), 0.43, "correct_refusal"),
    (UNANSWERABLE, Verdict(True, 1), 0.43, "false_accept"),
    (WEAK, None, 0.43, "missed"),                                     # below the floor: refused, no API call
    (WEAK, Verdict(True, 1), 0.30, "correct_answer"),                 # floor 0.30 lets it through
    (VERY_WEAK, Verdict(True, 1), 0.30, "missed"),
    # verifier unavailable -> retrieval-only policy decides
    (CLEAR_RIGHT, Verdict(False, error="x"), 0.43, "correct_answer"),
    (CLEAR_WRONG, Verdict(False, error="x"), 0.43, "wrong_answer"),
    (CLOSE_CALL, Verdict(False, error="x"), 0.43, "clarify_hit"),
    (UNANSWERABLE, Verdict(False, error="x"), 0.43, "false_accept"),
])
def test_verified_outcome(res, verdict, floor, expected):
    assert verified_outcome(res, verdict, floor, MIN_COS, MIN_MARGIN) == expected


def test_outcome_counts_and_diagnostics():
    rs = [CLEAR_RIGHT, CLEAR_WRONG, UNANSWERABLE, WEAK]
    verdicts = {"clear right": Verdict(True, 1), "clear wrong": Verdict(True, 2),
                "unanswerable but similar": Verdict(True, 0)}
    assert verified_outcomes(rs, verdicts, 0.43, MIN_COS, MIN_MARGIN) == {
        "correct_answer": 2, "correct_refusal": 1, "missed": 1}
    d = verifier_diagnostics(rs, verdicts, 0.43)
    assert d == {"called": 3, "kept": 1, "rescued": 1, "refused_unanswerable": 1}


def test_diagnostics_flag_regressions_and_unavailable_calls():
    rs = [CLEAR_RIGHT, CLEAR_WRONG]
    d = verifier_diagnostics(rs, {"clear right": Verdict(True, 0), "clear wrong": Verdict(False, error="x")}, 0.43)
    assert d == {"called": 2, "broke": 1, "unavailable": 1}


class FakeVerifier:
    def __init__(self, picks):
        self.picks, self.asked = picks, []

    def verify(self, question, candidates):
        self.asked.append((question, [c.question for c in candidates]))
        return Verdict(True, self.picks.get(question, 0), "fake", input_tokens=100, output_tokens=10, latency_s=1.0)


PAIRS = ["1. Q: First? A: One.", "2. Q: Second? A: Two.", "3. Q: Third? A: Three."]


def test_compute_verdicts_asks_only_queries_above_the_lowest_floor():
    fv = FakeVerifier({"clear right": 1})
    verdicts = ev.compute_verdicts(fv, [CLEAR_RIGHT, WEAK, VERY_WEAK], PAIRS, 0.30, workers=2)
    assert set(verdicts) == {"clear right", "weak"}
    assert fv.asked[0][1] == ["First?", "Second?", "Third?"] or fv.asked[1][1] == ["First?", "Second?", "Third?"]


def test_candidates_are_the_top_three_faqs_in_retrieval_order():
    cands = ev.candidates_for(CLOSE_CALL, PAIRS)
    assert [c.question for c in cands] == ["First?", "Second?", "Third?"]
    assert cands[1].answer == "Two."


def pooled_results():
    return [CLEAR_RIGHT, CLEAR_WRONG, CLOSE_CALL, UNANSWERABLE, WEAK]


def test_dev_report_builds_and_names_a_best_floor():
    rs = pooled_results()
    verdicts = {"clear right": Verdict(True, 1, "ok", input_tokens=500, output_tokens=20, latency_s=2.0),
                "clear wrong": Verdict(True, 2, "ok", input_tokens=500, output_tokens=20, latency_s=2.5),
                "close call": Verdict(True, 2, "ok", input_tokens=500, output_tokens=20, latency_s=3.0),
                "unanswerable but similar": Verdict(True, 0, "no entry covers it", input_tokens=500, output_tokens=20),
                "weak": Verdict(True, 0, "unrelated", input_tokens=500, output_tokens=20)}
    text, best = ev.report_dev(rs, verdicts, "claude-opus-5-5")
    assert best in ev.FLOORS and "rescued" in text and "Best on the dev pool" in text
    assert "P0 current" in text and "V43" in text and "V30" in text


def test_final_report_applies_the_preregistered_criteria():
    rs = [CLEAR_RIGHT, CLEAR_WRONG, CLOSE_CALL, UNANSWERABLE] * 6
    good = {"clear right": Verdict(True, 1), "clear wrong": Verdict(True, 2), "close call": Verdict(True, 2),
            "unanswerable but similar": Verdict(True, 0)}
    text, verdict = ev.report_final(rs, good, 0.43, "claude-opus-5-5")
    assert verdict == "PASS" and "Ship criteria" in text

    bad = dict(good, **{"clear right": Verdict(True, 0)})      # regresses a correct answer
    assert ev.report_final(rs, bad, 0.43, "claude-opus-5-5")[1] == "FAIL"

    broken = {k: Verdict(False, error="boom") for k in good}     # the API is down
    assert ev.report_final(rs, broken, 0.43, "claude-opus-5-5")[1] == "FAIL"


def test_script_refuses_to_run_without_a_key_instead_of_inventing_results(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["eval_verifier.py", "--dev"])
    with pytest.raises(SystemExit) as exc:
        ev.main()
    assert "ANTHROPIC_API_KEY" in str(exc.value) and "nothing is mocked" in str(exc.value)
