"""App wiring of the optional LLM verifier, with a FAKE verifier (no API) and the real retrieval."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import answer_verifier  # noqa: E402
from answer_verifier import Verdict  # noqa: E402


class FakeVerifier:
    def __init__(self, choice=1, available=True):
        self.choice, self.available, self.calls = choice, available, []

    def verify(self, question, candidates):
        self.calls.append((question, candidates))
        if not self.available:
            return Verdict(available=False, error="fake outage")
        return Verdict(available=True, choice=self.choice, reason="fake")


@pytest.fixture
def make_app(monkeypatch):
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:
        pytest.skip(f"embedding model not available: {type(error).__name__}")
    from streamlit.testing.v1 import AppTest

    old = os.getcwd()
    os.chdir(ROOT)

    def build(fake):
        monkeypatch.setattr(answer_verifier, "make_verifier", lambda *a, **k: fake)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        return at

    yield build
    os.chdir(old)


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    message = at.chat_message[-1]
    return (" ".join(m.value for m in message.markdown), " | ".join(c.value for c in message.caption))


def test_verified_answer_is_marked_and_shows_no_misleading_similarity_score(make_app):
    fake = FakeVerifier(choice=1)
    at = make_app(fake)
    text, caption = ask(at, "do you accept upi?")
    assert "payment methods" in text and "checked by Claude" in caption
    assert "Match confidence" not in caption
    question, candidates = fake.calls[0]
    assert question == "do you accept upi?" and 2 <= len(candidates) <= 3


def test_the_verifiers_pick_wins_even_when_it_is_not_retrievals_top_hit(make_app):
    fake = FakeVerifier(choice=2)
    at = make_app(fake)
    text, caption = ask(at, "do you accept upi?")
    runner_up = fake.calls[0][1][1]
    assert text.startswith(runner_up.answer)
    assert runner_up.question in caption


def test_none_of_the_candidates_answers_so_the_bot_says_it_does_not_know(make_app):
    at = make_app(FakeVerifier(choice=0))
    text, caption = ask(at, "do you accept upi?")
    assert "couldn't find" in text and "checked by Claude" not in caption
    assert not [b for b in at.button if b.key and b.key.startswith("option_")]


def test_a_failing_verifier_falls_back_to_the_retrieval_only_answer(make_app):
    at = make_app(FakeVerifier(available=False))
    text, caption = ask(at, "do you accept upi?")
    assert "payment methods" in text and "checked by Claude" not in caption
    assert "Match confidence" in caption       # the old behaviour, untouched


def test_verifier_is_not_called_for_questions_that_are_not_faq_questions(make_app):
    fake = FakeVerifier()
    at = make_app(fake)
    ask(at, "Show me veg starters under ₹250")      # menu route
    ask(at, "hello")                                # small talk
    ask(at, "table for 4 kal raat 8 baje")          # booking
    assert fake.calls == []


def test_without_a_verifier_nothing_changes(make_app):
    at = make_app(None)
    text, caption = ask(at, "do you accept upi?")
    assert "payment methods" in text and "checked by Claude" not in caption and "Match confidence" in caption
