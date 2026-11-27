"""Unit tests for the evaluation metrics themselves (a harness needs its own tests)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_harness import (  # noqa: E402
    FaqQuery,
    QueryResult,
    bootstrap_ci,
    choose_faq_threshold,
    decision_outcomes,
    evaluate_filter_parsing,
    faq_auroc,
    hit_at_k,
    ndcg_at_k,
    paired_bootstrap_diff,
    recall_at_k,
    reciprocal_rank,
    routing_fate,
    end_to_end_success,
    utility,
)


def test_hit_at_k():
    assert hit_at_k([3, 1, 2], {1}, 1) == 0.0
    assert hit_at_k([3, 1, 2], {1}, 2) == 1.0
    assert hit_at_k([3, 1, 2], {9}, 3) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([5, 6, 7], {5}) == 1.0
    assert reciprocal_rank([5, 6, 7], {7}) == pytest.approx(1 / 3)
    assert reciprocal_rank([5, 6, 7], {99}) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c", "d"], {"a", "d"}, 3) == 0.5
    assert recall_at_k(["a"], set(), 3) == 0.0


def test_ndcg_rewards_early_relevant_items():
    relevant = {"a", "b"}
    perfect = ndcg_at_k(["a", "b", "x", "y"], relevant, 4)
    late = ndcg_at_k(["x", "y", "a", "b"], relevant, 4)
    assert perfect == pytest.approx(1.0)
    assert 0 < late < perfect
    # hand calculation: relevant at ranks 3,4 -> (1/log2(4) + 1/log2(5)) / (1/log2(2) + 1/log2(3))
    expected = (1 / math.log2(4) + 1 / math.log2(5)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert late == pytest.approx(expected)


def test_bootstrap_ci_contains_mean_and_shrinks_with_more_data():
    rng = np.random.default_rng(1)
    small = rng.integers(0, 2, 30)
    large = np.tile(small, 10)  # same proportion, 10x the data
    m1, lo1, hi1 = bootstrap_ci(small)
    m2, lo2, hi2 = bootstrap_ci(large)
    assert lo1 <= m1 <= hi1 and lo2 <= m2 <= hi2
    assert (hi2 - lo2) < (hi1 - lo1)
    assert bootstrap_ci([1.0] * 20) == (1.0, 1.0, 1.0)


def test_paired_bootstrap_detects_a_real_difference_and_a_null():
    better = [1] * 40 + [0] * 10
    worse = [1] * 25 + [0] * 25
    d, lo, hi, p = paired_bootstrap_diff(better, worse)
    assert d > 0 and lo > 0 and p < 0.05
    d0, lo0, hi0, _ = paired_bootstrap_diff(worse, worse)
    assert d0 == 0 and lo0 <= 0 <= hi0


def _result(query, relevant, top_score, hit):
    """QueryResult whose top-1 is right (hit) or wrong."""
    rel = frozenset(relevant)
    ranked = [0, 1] if hit or not rel else [1, 0]
    q = FaqQuery(query, rel if rel else frozenset(), "exact", "dev")
    return QueryResult(q, ranked, top_score)


def test_decision_outcomes_and_utility():
    results = [
        _result("right+confident", {1}, 0.9, True),
        _result("wrong+confident", {1}, 0.8, False),
        _result("right+unsure", {1}, 0.3, True),
        _result("nothing+confident", set(), 0.7, False),
        _result("nothing+unsure", set(), 0.2, False),
    ]
    out = decision_outcomes(results, 0.5)
    assert out == {"correct_answer": 1, "wrong_answer": 1, "missed": 1,
                   "false_accept": 1, "correct_refusal": 1}
    # (+1 -1 -0.3 -1 +0) / 5
    assert utility(out) == pytest.approx(-1.3 / 5)


def test_choose_threshold_prefers_refusing_bad_matches():
    good = [_result(f"g{i}", {1}, 0.8, True) for i in range(10)]
    junk = [_result(f"j{i}", set(), 0.4, False) for i in range(10)]
    t, u = choose_faq_threshold(good + junk, split="dev")
    assert 0.4 < t <= 0.8 and u == pytest.approx(0.5)


def test_auroc_perfect_and_chance():
    ans = [_result(f"a{i}", {1}, 0.8 + i / 100, True) for i in range(5)]
    non = [_result(f"n{i}", set(), 0.2 + i / 100, False) for i in range(5)]
    assert faq_auroc(ans + non) == 1.0
    assert faq_auroc(ans) != faq_auroc(ans)  # one class only -> nan (nan != nan)


def test_filter_parsing_evaluator_counts_field_errors():
    expected = {"max_price": 300.0, "diet": "vegan", "spice": None,
                "gluten_free": False, "jain": False, "category": None}
    rows = [("q1", expected), ("q2", expected)]
    outputs = {
        "q1": dict(expected),
        "q2": dict(expected, max_price=250.0, jain=True),
    }
    result = evaluate_filter_parsing(lambda q: outputs[q], rows)
    assert result["exact"] == [1.0, 0.0]
    assert result["per_field"]["max_price"] == 0.5
    assert result["per_field"]["jain"] == 0.5
    assert result["per_field"]["diet"] == 1.0
    assert len(result["failures"]) == 1


@pytest.mark.parametrize(
    "relevant, route, fate",
    [
        ({3}, "faq", "ideal"),
        ({6}, "booking", "acceptable"),    # reservation FAQ served by the booking flow
        ({13}, "menu", "acceptable"),      # dietary FAQ served by menu search
        ({22}, "menu", "wrong feature"),   # payments are not a menu question
        ({3}, "out_of_scope", "dead end"),
        ({3}, "unsure", "dead end"),
        ({3}, "complaint", "dead end"),
    ],
)
def test_routing_fate(relevant, route, fate):
    assert routing_fate(relevant, route) == fate


def test_end_to_end_success_definition():
    assert end_to_end_success("acceptable", False)
    assert end_to_end_success("ideal", True)
    assert not end_to_end_success("ideal", False)
    assert not end_to_end_success("dead end", True)
