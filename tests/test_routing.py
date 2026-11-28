"""decide_route: the one function that sends every message somewhere."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intent_classifier import LABELS, Prediction  # noqa: E402
from routing import (  # noqa: E402
    DEAD_END_ROUTES,
    FAQ_OVERRIDE_COSINE,
    ROUTE_OF_LABEL,
    decide_route,
)
from faq_retrieval import FAQ_MIN_COSINE  # noqa: E402


def pred(label, confidence=0.9, accepted=True):
    return Prediction(label, confidence, {label: confidence}, accepted)


def test_every_intent_has_a_route():
    assert set(ROUTE_OF_LABEL) == set(LABELS)


@pytest.mark.parametrize("label, route", [
    ("booking", "reservation"), ("menu", "menu"), ("faq", "faq"),
    ("complaint", "complaint"), ("smalltalk", "smalltalk"), ("out_of_scope", "out_of_scope"),
])
def test_plain_routing_without_override(label, route):
    d = decide_route(pred(label))
    assert (d.route, d.reason) == (route, "classifier")


def test_unsure_prediction_asks_to_clarify():
    d = decide_route(pred("faq", 0.2, accepted=False))
    assert (d.route, d.label, d.reason) == ("clarify", "unsure", "unsure")


@pytest.mark.parametrize("label", ["complaint", "smalltalk", "out_of_scope"])
def test_override_rescues_dead_ends_when_faq_match_is_strong(label):
    d = decide_route(pred(label), faq_score=0.60, override_cosine=0.525)
    assert (d.route, d.label, d.reason) == ("faq", label, "faq-override")


def test_override_also_rescues_unsure():
    d = decide_route(pred("faq", 0.2, accepted=False), faq_score=0.6, override_cosine=0.525)
    assert d.route == "faq" and d.reason == "faq-override"


def test_override_needs_a_strong_enough_match_and_can_be_disabled():
    assert decide_route(pred("out_of_scope"), faq_score=0.50, override_cosine=0.525).route == "out_of_scope"
    assert decide_route(pred("out_of_scope"), faq_score=0.99, override_cosine=None).route == "out_of_scope"
    assert decide_route(pred("out_of_scope"), faq_score=None, override_cosine=0.525).route == "out_of_scope"


@pytest.mark.parametrize("label", ["booking", "menu", "faq"])
def test_override_never_touches_confident_working_routes(label):
    d = decide_route(pred(label), faq_score=0.99, override_cosine=0.1)
    assert d.reason == "classifier" and d.route == ROUTE_OF_LABEL[label]


def test_dead_end_routes_are_exactly_the_ones_without_retrieval():
    assert DEAD_END_ROUTES == {"complaint", "smalltalk", "out_of_scope", "clarify"}


def test_override_threshold_is_stricter_than_the_faq_answer_threshold():
    """If the override is on, it must be stricter than the answer threshold; otherwise it
    could route a message to the FAQ only to answer 'not found'. (None = override off.)"""
    if FAQ_OVERRIDE_COSINE is not None:
        assert FAQ_OVERRIDE_COSINE > FAQ_MIN_COSINE


def test_override_is_off_in_production_with_aliases():
    """With the Hinglish aliases the old 0.525 override tripled dev hijacks
    (reports/alias_experiment.md). Turning it back on needs new evidence."""
    assert FAQ_OVERRIDE_COSINE is None
