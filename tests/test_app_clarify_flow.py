"""The "did you mean ...?" buttons, tested through the real Streamlit app and the real model."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def app():
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:
        pytest.skip(f"embedding model not available: {type(error).__name__}")
    from streamlit.testing.v1 import AppTest

    import os
    old = os.getcwd()
    os.chdir(ROOT)   # the app opens data files by relative path
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        yield at
    finally:
        os.chdir(old)


def option_buttons(at):
    return [b for b in at.button if b.key and b.key.startswith("option_")]


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]


def last_reply(at):
    return " ".join(m.value for m in at.chat_message[-1].markdown)


def test_ambiguous_question_offers_options_and_tapping_one_answers_it(app):
    ask(app, "gst alag se judta hai kya")
    assert "Did you mean" in last_reply(app)
    options = option_buttons(app)
    assert 2 <= len(options) <= 3
    gst = [b for b in options if "GST" in b.label]
    assert gst, [b.label for b in options]       # the right FAQ is among the options

    gst[0].click().run()
    assert not app.exception
    assert "GST" in last_reply(app)              # the answer, not another menu of options
    assert option_buttons(app) == []             # the options are gone once one is chosen


def test_unanswered_options_expire_when_the_user_asks_something_new(app):
    ask(app, "gaadi park karne ki jagah hai kya")
    assert option_buttons(app)                   # unclear question -> options shown
    ask(app, "what is the dress code")
    assert option_buttons(app) == []             # a new question clears the old prompt
    assert "do not state a dress code" in last_reply(app)


def test_a_clear_question_is_answered_directly(app):
    ask(app, "do you accept upi?")
    assert "payment methods" in last_reply(app) and option_buttons(app) == []
