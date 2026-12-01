"""Book, then cancel or change, through the real Streamlit app (real routing, real model, temp storage)."""

import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def app(tmp_path, monkeypatch):
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:
        pytest.skip(f"embedding model not available: {type(error).__name__}")
    from streamlit.testing.v1 import AppTest

    url = f"sqlite:///{tmp_path / 'bookings.db'}"
    monkeypatch.setenv("DATABASE_URL", url)                        # never touch the real database
    monkeypatch.delenv("DAILY_DISH_VERIFY", raising=False)
    old = os.getcwd()
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    import storage
    at.store = storage.get_store(url)
    yield at
    os.chdir(old)


def say(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    message = at.chat_message[-1]
    return " ".join(m.value for m in message.markdown), " | ".join(c.value for c in message.caption)


def rows(at):
    """Every version ever written, oldest first."""
    return at.store.history()


def book(at):
    """Make a real booking for tomorrow 8 pm through the chat; returns its ID."""
    say(at, "Book a table for 4 kal raat 8 baje under the name Anuj Sawant, 98765 43210")
    say(at, "no")
    text, _ = say(at, "yes")
    booking_id = re.search(r"DD-[0-9A-F]{6}", text).group(0)
    assert [r["status"] for r in rows(at)] == ["confirmed"]
    return booking_id


def test_book_then_cancel_through_the_chat(app):
    booking_id = book(app)

    text, caption = say(app, "cancel my booking")
    assert "mobile number" in text and "Booking assistant" in caption
    assert "cancel / change booking" in caption          # routed by the rule, not read as a NEW booking
    assert app.session_state.reservation.stage == "idle"

    text, _ = say(app, f"98765 43210 {booking_id}")
    assert "Shall I **cancel**" in text and booking_id in text
    text, _ = say(app, "yes")
    assert "Booking cancelled" in text
    assert [r["status"] for r in rows(app)] == ["confirmed", "cancelled"]      # history kept, latest wins


def test_book_then_change_the_guest_count(app):
    booking_id = book(app)
    say(app, f"I want to change my booking {booking_id}, number 9876543210")
    text, _ = say(app, "make it 6 people")
    assert "4 → **6**" in text
    text, _ = say(app, "yes")
    assert "Booking updated" in text
    history = rows(app)
    assert [(r["version"], r["guests"]) for r in history] == [(1, 4), (2, 6)]


def test_hinglish_cancel_request_is_understood(app):
    booking_id = book(app)
    text, _ = say(app, "booking cancel karna hai")
    assert "mobile number" in text
    say(app, f"9876543210 {booking_id}")
    text, _ = say(app, "haan")
    assert "Booking cancelled" in text


def test_a_side_question_in_the_middle_is_answered_and_the_cancel_stays_open(app):
    booking_id = book(app)
    say(app, f"cancel my booking {booking_id} 9876543210")
    text, _ = say(app, "do you accept upi?")
    assert "payment methods" in text and "Your booking change is still open" in text
    text, _ = say(app, "yes")
    assert "Booking cancelled" in text


def test_the_policy_question_gets_a_direct_answer_and_starts_nothing(app):
    text, _ = say(app, "what is your cancellation policy")
    assert "2 hours" in text and "chat" in text
    assert app.session_state.manage.stage == "idle" and app.session_state.reservation.stage == "idle"


def test_wrong_details_are_not_acted_on(app):
    booking_id = book(app)
    text, _ = say(app, f"cancel my booking {booking_id} 9123456789")
    assert "couldn't find a confirmed booking" in text
    assert [r["status"] for r in rows(app)] == ["confirmed"]


def test_a_new_booking_request_still_works_after_a_cancel(app):
    booking_id = book(app)
    say(app, f"cancel my booking {booking_id} 9876543210")
    say(app, "yes")
    text, _ = say(app, "table for 2 kal raat 9 baje")
    assert "name" in text.lower()
    assert app.session_state.reservation.stage == "collecting"
