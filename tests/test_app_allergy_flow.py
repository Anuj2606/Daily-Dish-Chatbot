"""Allergy safety through the real Streamlit app: real intent classifier, real retrieval, temporary database."""

import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import allergy  # noqa: E402
import llm_providers  # noqa: E402
from canned_replies import RETIRED_PLACEHOLDER_PHONE  # noqa: E402   (used only to assert it is ABSENT from allergy answers)
from llm_providers import ScriptedProvider  # noqa: E402
from scripts import eval_allergy  # noqa: E402

TRIGGERS = [r for r in eval_allergy.load(ROOT / "data" / "allergy_dev.csv") if r["expect"] == "trigger"]
SAMPLE = TRIGGERS[::4]            # every 4th message of the dev set (about 30), through the full app


def _build(tmp_path, monkeypatch, provider=None):
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:
        pytest.skip(f"embedding model not available: {type(error).__name__}")
    from streamlit.testing.v1 import AppTest
    import rag_answer
    import storage

    url = f"sqlite:///{tmp_path / 'app.db'}"
    monkeypatch.setenv("DATABASE_URL", url)                                       # never touch the real database
    monkeypatch.delenv("DAILY_DISH_VERIFY", raising=False)
    monkeypatch.setitem(rag_answer.RAG, "cache_dir", tmp_path / "rag-cache")
    monkeypatch.setattr(llm_providers, "get_llm_provider", lambda *a, **k: provider)
    old = os.getcwd()
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    at.store = storage.get_store(url)
    return at, old


@pytest.fixture
def app(tmp_path, monkeypatch):
    at, old = _build(tmp_path, monkeypatch)
    yield at
    os.chdir(old)


@pytest.fixture
def app_with_rag(tmp_path, monkeypatch):
    provider = ScriptedProvider(['{"answerable": true, "answer": "Pets are not allowed inside the restaurant.", "citations": [1]}'] * 3)
    at, old = _build(tmp_path, monkeypatch, provider)
    at.provider = provider
    yield at
    os.chdir(old)


def say(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    message = at.chat_message[-1]
    return "\n".join(m.value for m in message.markdown), " | ".join(c.value for c in message.caption)


# ============================================================
# allergy messages never become recommendations
# ============================================================

@pytest.mark.parametrize("row", SAMPLE, ids=lambda r: r["id"])
def test_allergy_messages_get_the_safety_answer(app, row):
    text, caption = say(app, row["text"])
    assert "Intent: allergy" in caption and "illustrative SAMPLE data, not verified by the restaurant" in caption
    assert any(line in text for line in allergy.STAFF_LINES)
    assert RETIRED_PLACEHOLDER_PHONE not in text and not allergy._PHONE_LIKE.search(text)
    for forbidden in ("You might enjoy", "Here's what I found", "sorry about your experience", "can only help with things related"):
        assert forbidden not in text, (row["text"], forbidden)


def test_the_original_failure_is_fixed(app):
    """'I am allergic to cashews. Which dishes should I avoid?' used to answer 'You might enjoy: Chicken Chettinad...'."""
    text, caption = say(app, "I am allergic to cashews. Which dishes should I avoid?")
    assert "Malai Kofta" in text and "Paneer Butter Masala" in text and "Pistachio Kulfi" in text
    assert "I cannot confirm that any dish is free of nuts" in text
    assert "You might enjoy" not in text and "Chicken Chettinad" not in text and "Dal Tadka" not in text


def test_dishes_without_cashew_no_longer_returns_the_cashew_dish(app):
    """Used to return Malai Kofta (whose own description says 'creamy cashew gravy') as a dish WITHOUT cashew."""
    text, _ = say(app, "dishes without cashew")
    assert "illustrative sample records, which have not yet been verified by the restaurant" in text
    assert "Here's what I found" not in text and "You might enjoy" not in text


def test_misrouted_before_now_answered(app):
    complaint_text, _ = say(app, "does the malai kofta contain nuts")          # used to get "I'm really sorry about your experience"
    assert "Malai Kofta** contains nuts" in complaint_text or "contains nuts" in complaint_text
    out_of_scope, _ = say(app, "my son is allergic to peanuts")                # used to get "I can only help with things related to The Daily Dish"
    assert "peanuts" in out_of_scope and allergy.STAFF_LINES[0] in out_of_scope and RETIRED_PLACEHOLDER_PHONE not in out_of_scope


def test_hinglish_question_gets_a_hinglish_answer(app):
    text, _ = say(app, "mujhe kaju se allergy hai kaunsi dish nahi leni chahiye")
    assert "shukriya" in text and "Malai Kofta" in text and allergy.STAFF_LINES[1] in text and RETIRED_PLACEHOLDER_PHONE not in text


def test_emergency_message(app):
    text, _ = say(app, "my son is having an allergic reaction")
    assert "112" in text


def test_allergy_questions_never_reach_the_language_model(app_with_rag):
    text, _ = say(app_with_rag, "I am allergic to cashews. Which dishes should I avoid?")
    assert "Malai Kofta" in text and app_with_rag.provider.calls == []


# ============================================================
# ordinary questions are unchanged
# ============================================================

def test_menu_faq_and_preference_questions_still_work(app):
    text, caption = say(app, "veg starters under ₹250")
    assert "Here's what I found" in text and "Samosa Chaat" in text and "ℹ️" not in text
    text, caption = say(app, "any jain options")
    assert "Jain" in text and "ℹ️" not in text and "Intent: menu" in caption
    text, caption = say(app, "do you have parking available?")
    assert "valet parking" in text and "ℹ️" not in text
    text, caption = say(app, "what are your opening hours?")
    assert "12:00 PM" in text and "Intent: faq" in caption and "Sample data" in text


def test_plain_gluten_free_question_stays_on_the_menu_with_a_cross_contact_note(app):
    text, caption = say(app, "any gluten free options")
    assert "Here's what I found" in text and "Intent: menu" in caption
    assert "cross-contact" in text and "restaurant staff" in text and RETIRED_PLACEHOLDER_PHONE not in text
    assert "Gajar Ka Halwa" in text or "Jeera Rice" in text                    # the menu list itself is unchanged


def test_medical_gluten_question_goes_to_the_safety_handler(app):
    text, caption = say(app, "I have celiac disease, any gluten free options?")
    assert "Intent: allergy" in caption and "Here's what I found" not in text
    assert "I cannot confirm that any dish is free of gluten" in text


def test_ingredient_request_gets_a_note_not_a_hijack(app):
    text, caption = say(app, "show me prawn starters")
    assert "Intent: menu" in caption and "If you have an allergy" in text


def test_booking_still_works(app):
    say(app, "Book a table for 4 kal raat 8 baje under the name Anuj Sawant, 98765 43210")
    say(app, "no")
    text, _ = say(app, "yes")
    assert "Booking confirmed" in text and len(app.store.all_bookings()) == 1


def test_rag_still_answers_ordinary_policy_questions(app_with_rag):
    text, caption = say(app_with_rag, "are pets allowed inside the restaurant?")
    assert text.startswith("Pets are not allowed inside the restaurant.") and "Sample data" in text and "Sources:" in caption and len(app_with_rag.provider.calls) == 1


# ============================================================
# allergy during a booking: answered, NOT stored
# ============================================================

def test_allergy_mid_booking_is_answered_but_not_saved_in_the_booking(app):
    say(app, "Book a table for 4 kal raat 8 baje under the name Anuj Sawant, 98765 43210")
    assert app.session_state["reservation"].stage != "idle"
    text, caption = say(app, "I have a severe nut allergy")                       # at the "any special request?" step
    assert "Intent: allergy" in caption and allergy.STAFF_LINES[0] in text and RETIRED_PLACEHOLDER_PHONE not in text
    assert "not saved this in your booking" in text
    assert "Your table booking is still in progress" in text                    # the usual reminder, the booking continues
    assert app.session_state["reservation"].stage != "idle"

    say(app, "no")
    text, _ = say(app, "yes")
    assert "Booking confirmed" in text
    stored = app.store.all_bookings() + app.store.history()
    assert len(app.store.all_bookings()) == 1
    for row in stored:
        for value in row.values():
            assert "allerg" not in str(value).lower() and "nut" not in str(value).lower(), (row, value)
    assert app.store.all_bookings()[0]["notes"] == ""


def test_special_request_field_cannot_be_used_to_smuggle_an_allergy_into_the_notes(app):
    say(app, "Book a table for 4 kal raat 8 baje under the name Anuj Sawant, 98765 43210")
    for phrase in ("no nuts please", "peanut allergy", "kaju se allergy hai", "gluten intolerant"):
        text, caption = say(app, phrase)
        assert "Intent: allergy" in caption, phrase
    say(app, "no")
    say(app, "yes")
    assert app.store.all_bookings()[0]["notes"] == ""


def test_allergy_during_a_cancel_or_change_conversation(app):
    say(app, "Book a table for 4 kal raat 8 baje under the name Anuj Sawant, 98765 43210")
    say(app, "no")
    say(app, "yes")
    say(app, "I want to cancel my booking")
    assert app.session_state["manage"].stage != "idle"
    text, caption = say(app, "I'm allergic to peanuts")
    assert "Intent: allergy" in caption and "Your booking change is still open" in text
    assert app.session_state["manage"].stage != "idle"


# ============================================================
# nothing about an allergy is logged or stored
# ============================================================

def test_the_feedback_log_receives_a_placeholder_not_the_question(app):
    say(app, "I am allergic to cashews. Which dishes should I avoid?")
    assistant = app.session_state["messages"][-1]
    assert assistant["question"] == allergy.PLACEHOLDER_QUESTION
    assert "cashew" not in assistant["question"].lower()
    say(app, "do you have parking available?")
    assert app.session_state["messages"][-1]["question"] == "do you have parking available?"      # ordinary questions unchanged


def test_nothing_is_written_to_the_database_by_an_allergy_conversation(app):
    for text in ("I am allergic to cashews", "does the malai kofta contain nuts", "no dairy please", "my son is having a reaction"):
        say(app, text)
    assert app.store.all_bookings() == [] and app.store.history() == []
    assert app.store.complaint_rows() == [] and app.store.feedback_rows() == []
    assert app.store.outbox_rows() == []


def test_the_ordinary_faq_no_longer_promises_unverified_practices(app):
    """The kitchen and Jain FAQ answers, reached through ordinary (non-medical) questions, now carry the qualified wording.
    (FAQ #13 and #16 are checked from the FAQ text in test_allergy.py: the app routes those two questions to the menu list.)"""
    text, _ = say(app, "is your kitchen pure vegetarian?")
    assert "separate utensils" not in text and "not described here" in text
    text, _ = say(app, "can you accommodate jain diets?")
    assert "Jain Thali" in text and "Lababdar" in text and "several dishes made without" not in text


def test_no_allergy_answer_in_the_app_ever_shows_a_phone_number(app):
    for row in SAMPLE:
        text, _ = say(app, row["text"])
        assert RETIRED_PLACEHOLDER_PHONE not in text and not allergy._PHONE_LIKE.search(text), row["text"]


# ============================================================
# R7: the safety note on canned replies, only when it is genuinely relevant
# ============================================================

def test_r7_one_word_allergen_message_gets_the_clarify_reply_plus_a_safety_note(app):
    text, caption = say(app, "prawns?")
    assert "Intent: allergy" not in caption                                     # not a trigger: stays on its normal route
    assert "If you have an allergy" in text and "restaurant staff" in text and RETIRED_PLACEHOLDER_PHONE not in text.split("If you have an allergy")[1]


def test_r7_complaint_naming_an_allergen_word_gets_the_note(app):
    text, _ = say(app, "the fish was cold and the service was slow")
    assert "If you have an allergy" in text


def test_r7_out_of_scope_message_with_an_allergen_word_gets_the_note(app):
    text, _ = say(app, "tell me about wheat prices in india")
    assert "If you have an allergy" in text


def test_r7_canned_replies_without_an_allergen_get_no_note(app):
    for message in ["asdf qwerty zzz", "who won the cricket match", "the food was cold and the service was slow"]:
        text, _ = say(app, message)
        assert "If you have an allergy" not in text and "gluten-free" not in text.lower().split("cross-contact")[0], message


def test_r7_smalltalk_never_gets_a_note(app):
    for message in ["hello", "thank you so much", "good evening"]:
        text, _ = say(app, message)
        assert "If you have an allergy" not in text, message


def test_r7_existing_menu_note_is_added_once(app):
    text, _ = say(app, "show me prawn starters")
    assert text.count("If you have an allergy") == 1
