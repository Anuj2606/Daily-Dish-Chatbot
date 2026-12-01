"""App wiring of grounded generation, with a SCRIPTED model (no API) and the real retrieval + reranker."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm_providers  # noqa: E402
from llm_providers import LLMResult, ScriptedProvider  # noqa: E402


def reply(answerable=True, answer="Bookings can be made in this chat up to 60 days in advance.", citations=(1,)):
    return json.dumps({"answerable": answerable, "answer": answer, "citations": list(citations)})


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:
        pytest.skip(f"embedding model not available: {type(error).__name__}")
    from streamlit.testing.v1 import AppTest
    import rag_answer

    monkeypatch.setitem(rag_answer.RAG, "cache_dir", tmp_path / "rag-cache")       # no cross-test cache hits
    old = os.getcwd()
    os.chdir(ROOT)

    def build(provider):
        monkeypatch.setattr(llm_providers, "get_llm_provider", lambda *a, **k: provider)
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


def test_off_by_default_nothing_changes(make_app):
    at = make_app(None)
    text, caption = ask(at, "do you have parking available?")
    assert "valet parking" in text and "FAQ #" in caption and "Sources:" not in caption


def test_generated_answer_shows_its_sources(make_app):
    provider = ScriptedProvider([reply()])
    at = make_app(provider)
    text, caption = ask(at, "how far in advance can I book a table?")
    assert text.startswith("Bookings can be made in this chat up to 60 days in advance.")
    assert "Sources:" in caption and "AI answer" in caption and len(provider.calls) == 1
    assert "how far in advance can I book a table?" in provider.calls[0]["user"]


def test_a_provider_outage_shows_the_passage_as_written(make_app):
    at = make_app(ScriptedProvider([LLMResult(ok=False, error="HTTP 503")]))
    text, caption = ask(at, "how far in advance can I book a table?")
    assert "60 days in advance" in text and "{" not in text and "shown as written" in caption


def test_an_invented_number_is_caught_and_the_passage_is_shown(make_app):
    at = make_app(ScriptedProvider([reply(answer="You can book up to 9999 days in advance.", citations=(1,))]))
    text, caption = ask(at, "how far in advance can I book a table?")
    assert "9999" not in text and "60 days in advance" in text and "shown as written" in caption


def test_model_says_unanswerable_so_the_bot_says_it_does_not_know(make_app):
    at = make_app(ScriptedProvider([reply(False, "", [])]))
    text, _ = ask(at, "do you have a rooftop section?")
    assert "not sure" in text and "contact the restaurant" in text and "1234 5678" not in text


def test_booking_menu_and_off_topic_never_reach_the_model(make_app):
    provider = ScriptedProvider([reply()] * 5)
    at = make_app(provider)
    ask(at, "veg starters under ₹250")
    ask(at, "who is the prime minister of japan")
    ask(at, "i want to book a table")
    assert provider.calls == []
