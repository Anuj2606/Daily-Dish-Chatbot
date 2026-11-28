"""The evaluation data must stay valid, otherwise every number built on it is meaningless."""

import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    BOOKING_FAQS,
    MENU_FAQS,
    load_faq_eval,
    load_filter_eval,
    load_menu_search_eval,
)
from faq_loader import load_faq_pairs, split_question_answer  # noqa: E402
from intent_classifier import load_dataset  # noqa: E402
from menu_search import load_menu  # noqa: E402

# faq number -> text its question must contain. If someone renumbers the PDF,
# every expected answer in eval_faq.csv would silently become wrong; this catches it.
FAQ_KEYWORDS = {
    1: "hours", 2: "located", 3: "phone", 4: "parking", 5: "need a reservation",
    6: "make a reservation", 7: "largest party", 8: "outdoor", 9: "hold my table",
    10: "birthdays", 11: "cuisine", 12: "popular", 13: "vegetarian or vegan",
    14: "pure vegetarian", 15: "jain", 16: "gluten", 17: "spice level", 18: "kids",
    19: "menu available online", 20: "takeout", 21: "alcohol", 22: "payment",
    23: "gst", 24: "wi-fi", 25: "wheelchair", 26: "gift", 27: "daily specials",
    28: "lunch offer", 29: "own cake", 30: "dress code", 31: "bulk",
}


@pytest.fixture(scope="module")
def faq_questions():
    pairs = load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))
    return [split_question_answer(p)[0].lower() for p in pairs]


@pytest.fixture(scope="module")
def faq_eval():
    return load_faq_eval(ROOT / "data" / "eval_faq.csv")


def test_faq_numbering_matches_the_pdf(faq_questions):
    assert len(faq_questions) == len(FAQ_KEYWORDS)
    for number, keyword in FAQ_KEYWORDS.items():
        assert keyword in faq_questions[number - 1], (number, keyword, faq_questions[number - 1])


def test_alt_route_sets_reference_real_faqs():
    assert BOOKING_FAQS | MENU_FAQS <= set(FAQ_KEYWORDS)
    assert not BOOKING_FAQS & MENU_FAQS


def test_faq_eval_is_well_formed(faq_eval):
    kinds = {"exact", "paraphrase", "hinglish", "typo", "unanswerable", "offtopic"}
    assert {q.kind for q in faq_eval} <= kinds
    assert {q.split for q in faq_eval} == {"dev", "test"}
    texts = [q.query.lower() for q in faq_eval]
    assert len(texts) == len(set(texts)), "duplicate eval queries"
    for q in faq_eval:
        assert q.relevant <= set(FAQ_KEYWORDS)
        assert q.answerable == (q.kind not in ("unanswerable", "offtopic"))


def test_every_faq_is_tested_in_both_splits(faq_eval):
    for number in FAQ_KEYWORDS:
        splits = {q.split for q in faq_eval if number in q.relevant}
        assert splits == {"dev", "test"}, number


def test_splits_are_balanced_enough(faq_eval):
    for split in ("dev", "test"):
        counts = Counter(q.kind for q in faq_eval if q.split == split)
        assert counts["hinglish"] >= 10 and counts["paraphrase"] >= 20
        assert counts["unanswerable"] >= 8


def test_eval_queries_are_not_in_the_intent_training_data(faq_eval):
    """Otherwise the end-to-end numbers would be contaminated."""
    train_texts, _ = load_dataset(ROOT / "data" / "intents_train.csv")
    leaked = {q.query.lower() for q in faq_eval} & {t.lower() for t in train_texts}
    assert not leaked


def test_menu_eval_references_real_dishes():
    names = set(load_menu(ROOT / "menu.csv")["name"])
    for query, relevant in load_menu_search_eval(ROOT / "data" / "eval_menu_search.csv"):
        assert relevant <= names, (query, relevant - names)


def test_filter_eval_is_well_formed():
    categories = set(load_menu(ROOT / "menu.csv")["category"])
    rows = load_filter_eval(ROOT / "data" / "eval_menu_filters.csv")
    assert len(rows) >= 40
    assert len({q.lower() for q, _ in rows}) == len(rows)
    for query, expected in rows:
        assert expected["category"] in categories | {None}, query
        assert expected["diet"] in {None, "vegan", "vegetarian", "non-vegetarian"}, query
        assert expected["spice"] in {None, "mild", "spicy"}, query
    # both positive and negative (no filter expected) cases are present
    assert any(not any(e.values()) for _, e in rows)
    assert any(any(e.values()) for _, e in rows)


def test_holdout_files_are_well_formed_and_unseen():
    holdout = load_faq_eval(ROOT / "data" / "holdout_faq.csv")
    assert len(holdout) >= 50 and {q.split for q in holdout} == {"holdout"}
    for q in holdout:
        assert q.relevant <= set(FAQ_KEYWORDS)
    assert {q.kind for q in holdout} >= {"paraphrase", "hinglish", "unanswerable"}
    texts = {q.query.lower() for q in holdout}
    texts |= {t.lower() for t in load_dataset(ROOT / "data" / "holdout_harm.csv")[0]}
    seen = {q.query.lower() for q in load_faq_eval(ROOT / "data" / "eval_faq.csv")}
    for f in ("intents_train.csv", "intents_train_extra.csv", "intents_test.csv"):
        seen |= {t.lower() for t in load_dataset(ROOT / "data" / f)[0]}
    assert not texts & seen


def test_holdout2_files_are_well_formed_and_unseen():
    holdout = load_faq_eval(ROOT / "data" / "holdout2_faq.csv")
    assert len(holdout) >= 60 and {q.split for q in holdout} == {"holdout2"}
    for q in holdout:
        assert q.relevant <= set(FAQ_KEYWORDS)
    assert sum(q.kind == "hinglish" for q in holdout) >= 20
    texts = {q.query.lower() for q in holdout}
    texts |= {t.lower() for t in load_dataset(ROOT / "data" / "holdout2_harm.csv")[0]}
    seen = {q.query.lower() for n in ("eval_faq.csv", "holdout_faq.csv") for q in load_faq_eval(ROOT / "data" / n)}
    for f in ("intents_train.csv", "intents_train_extra.csv", "intents_test.csv", "holdout_harm.csv"):
        seen |= {t.lower() for t in load_dataset(ROOT / "data" / f)[0]}
    assert not texts & seen


def test_holdout3_is_well_formed_and_has_enough_unanswerable_questions():
    holdout = load_faq_eval(ROOT / "data" / "holdout3_faq.csv")
    assert {q.split for q in holdout} == {"holdout3"}
    unanswerable = [q for q in holdout if not q.answerable]
    assert len(unanswerable) >= 30, "the earlier holdouts had too few unanswerable queries to judge false accepts"
    assert sum(q.kind == "hinglish" for q in holdout) >= 20
    for q in holdout:
        assert q.relevant <= set(FAQ_KEYWORDS)
    seen = {q.query.lower() for n in ("eval_faq.csv", "holdout_faq.csv", "holdout2_faq.csv") for q in load_faq_eval(ROOT / "data" / n)}
    assert not {q.query.lower() for q in holdout} & seen


def test_holdout4_is_the_fresh_verifier_holdout_and_must_stay_unseen():
    """holdout4 was written BEFORE any LLM call. If its results ever drive a prompt or policy change,
    write a new holdout instead of reusing it (see scripts/eval_verifier.py)."""
    holdout = load_faq_eval(ROOT / "data" / "holdout4_faq.csv")
    assert {q.split for q in holdout} == {"holdout4"}
    assert sum(not q.answerable for q in holdout) >= 40
    assert sum(q.kind == "hinglish" for q in holdout) >= 25
    for q in holdout:
        assert q.relevant <= set(FAQ_KEYWORDS)
    seen = {q.query.lower() for n in ("eval_faq.csv", "holdout_faq.csv", "holdout2_faq.csv", "holdout3_faq.csv")
            for q in load_faq_eval(ROOT / "data" / n)}
    assert not {q.query.lower() for q in holdout} & seen
