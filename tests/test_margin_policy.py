"""Answer / clarify / refuse decision and its evaluation helpers."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_harness import (  # noqa: E402
    DecisionCosts,
    FaqQuery,
    QueryResult,
    policy_action,
    policy_outcomes,
    policy_utility,
    top_margin,
)
from faq_retrieval import FAQ_CLARIFY_K, FAQ_MIN_COSINE, Hit, faq_decision  # noqa: E402


def hits(*scores):
    return [Hit(i, s) for i, s in enumerate(scores)]


def test_decision_refuses_weak_matches_regardless_of_margin():
    assert faq_decision(hits(0.30, 0.10), 0.43, 0.05) == "refuse"
    assert faq_decision(hits(0.42, 0.10), 0.43, None) == "refuse"


def test_decision_answers_when_clear_and_clarifies_when_close():
    assert faq_decision(hits(0.70, 0.40), 0.43, 0.10) == "answer"
    assert faq_decision(hits(0.70, 0.66), 0.43, 0.10) == "clarify"
    assert faq_decision(hits(0.70, 0.60), 0.43, 0.10) == "answer"      # margin exactly 0.10 -> answer


def test_margin_policy_off_means_old_behaviour():
    assert faq_decision(hits(0.70, 0.699), 0.43, None) == "answer"


def test_single_hit_cannot_clarify():
    assert faq_decision(hits(0.7), 0.43, 0.5) == "answer"


def _result(relevant, top3, kind="paraphrase"):
    q = FaqQuery("q", frozenset(relevant), kind if relevant else "unanswerable", "dev")
    ranked = [i for i, _ in top3]
    return QueryResult(q, ranked, top3[0][1], top3)


def test_policy_outcomes_cover_every_case():
    rs = [
        _result({1}, [(0, 0.80), (1, 0.40), (2, 0.30)]),   # answer, correct
        _result({1}, [(2, 0.80), (0, 0.40), (1, 0.30)]),   # answer, wrong
        _result({1}, [(0, 0.60), (1, 0.58), (2, 0.30)]),   # clarify, right FAQ among options
        _result({1}, [(2, 0.60), (3, 0.58), (4, 0.30)]),   # clarify, right FAQ NOT offered
        _result({1}, [(0, 0.30), (1, 0.20), (2, 0.10)]),   # refuse an answerable query
        _result(set(), [(0, 0.80), (1, 0.30), (2, 0.20)]),  # unanswerable but confident
        _result(set(), [(0, 0.60), (1, 0.58), (2, 0.20)]),  # unanswerable, clarify
        _result(set(), [(0, 0.20), (1, 0.10), (2, 0.05)]),  # unanswerable, refuse
    ]
    o = policy_outcomes(rs, 0.43, 0.05)
    assert o == {"correct_answer": 1, "wrong_answer": 1, "clarify_hit": 1, "clarify_miss": 1,
                 "missed": 1, "false_accept": 1, "clarify_unanswerable": 1, "correct_refusal": 1}
    # with the margin policy off nothing is ever clarified
    assert not any(k.startswith("clarify") for k in policy_outcomes(rs, 0.43, None))


def test_policy_utility_arithmetic():
    o = {"correct_answer": 1, "wrong_answer": 1, "clarify_hit": 1, "clarify_miss": 1,
         "missed": 1, "false_accept": 1, "clarify_unanswerable": 1, "correct_refusal": 1}
    # +1 -1 +0.7 -0.3 -0.3 -1 -0.3 +0  = -1.2, over 8 queries
    assert policy_utility(o) == pytest.approx(-1.2 / 8)
    cheap = DecisionCosts(clarify=0.0)
    assert policy_utility(o, cheap) > policy_utility(o)


def test_clarifying_beats_guessing_when_the_runner_up_is_often_right():
    close_calls = [_result({1}, [(2, 0.60), (0, 0.59), (1, 0.58)]) for _ in range(5)]
    guess = policy_utility(policy_outcomes(close_calls, 0.43, None))      # confident and wrong
    ask = policy_utility(policy_outcomes(close_calls, 0.43, 0.05))        # offers the right FAQ
    assert ask > guess


def test_top_margin_and_constants():
    assert top_margin(_result({1}, [(0, 0.8), (1, 0.5), (2, 0.1)])) == pytest.approx(0.3)
    assert FAQ_CLARIFY_K == 3 and FAQ_MIN_COSINE == 0.43
    assert policy_action(_result({1}, [(0, 0.8), (1, 0.79)]), 0.43, 0.05) == "clarify"
