"""The database wired into the bot: races inside a conversation, logging, outages and restarts."""

import os
import sys
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reservation import ReservationState, handle_message  # noqa: E402
from storage import SlotFull  # noqa: E402

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
TOMORROW = date(2026, 11, 28)
SEATS = dict(phone="+91 91234 56789")


def other_guests(store, guests):
    return store.create_booking({"name": "Someone Else", "phone": SEATS["phone"], "guests": guests,
                                 "date": TOMORROW.isoformat(), "time": "20:00"}, NOW, 40, 90)


# ---------- a slot that fills up while the guest is still talking ----------

def test_new_booking_whose_slot_filled_up_before_the_final_yes_is_refused_politely(store):
    state = ReservationState()

    def say(text):
        return handle_message(state, text, NOW, store=store)

    say("Book a table for 6 kal raat 8 baje under the name Anuj, 9876543210")
    assert "confirm your booking" in say("no")           # the guest is about to say yes ...
    other_guests(store, 36)                               # ... and meanwhile 36 other guests take the slot
    reply = say("yes")
    assert "just filled up" in reply and "What time" in reply
    assert state.asked == "time" and state.stage == "collecting"
    assert store.all_bookings()[0]["name"] == "Someone Else" and len(store.all_bookings()) == 1

    assert "confirm your booking" in say("10 pm")        # a later slot is still free: the same conversation continues
    assert "Booking confirmed" in say("yes")
    assert sorted(b["guests"] for b in store.all_bookings()) == [6, 36]


def _booking_and_modify_chat(store):
    from booking_management import ManageState, handle_manage_message

    bid = store.create_booking({"name": "Anuj Sawant", "phone": "+91 98765 43210", "guests": 4,
                                "date": TOMORROW.isoformat(), "time": "20:00"}, NOW, 40, 90)
    state = ManageState()

    def say(text):
        return handle_manage_message(state, text, NOW, store=store)

    say(f"change my booking {bid} 9876543210")
    assert "Reply **yes**" in say("make it 8 people")
    return bid, state, say


def test_changing_a_booking_into_a_slot_that_filled_up_meanwhile_is_refused(store):
    bid, state, say = _booking_and_modify_chat(store)
    other_guests(store, 34)                               # 34 + 8 > 40 now
    reply = say("yes")
    assert "fully booked" in reply                        # the flow re-checks the slot before writing
    assert store.get_booking(bid)["guests"] == 4 and store.get_booking(bid)["version"] == 1
    assert state.stage == "modify_collect"


def test_the_database_itself_refuses_when_the_slot_fills_between_the_recheck_and_the_write(store, monkeypatch):
    """The narrow window: the flow's own re-check passed, then someone else took the seats. Forced here."""
    import booking_management

    bid, state, say = _booking_and_modify_chat(store)
    # pretend the flow's own re-check passed (no messages, the change still valid)
    monkeypatch.setattr(booking_management, "_preview", lambda *a, **k: ([], dict(state.changes)))
    other_guests(store, 34)
    reply = say("yes")
    assert "just filled up" in reply
    assert store.get_booking(bid)["guests"] == 4 and store.get_booking(bid)["version"] == 1
    assert [h["action"] for h in store.history(bid)] == ["created"]       # nothing half-written
    assert state.stage == "modify_collect"


def test_a_booking_changed_elsewhere_between_lookup_and_confirm_is_not_overwritten(store):
    from booking_management import ManageState, handle_manage_message

    bid = store.create_booking({"name": "Anuj Sawant", "phone": "+91 98765 43210", "guests": 4,
                                "date": TOMORROW.isoformat(), "time": "20:00"}, NOW, 40, 90)
    state = ManageState()

    def say(text):
        return handle_manage_message(state, text, NOW, store=store)

    say(f"cancel my booking {bid} 9876543210")
    store.update_booking(bid, {"guests": 5}, NOW, 1, capacity=40, dining_minutes=90)   # another session edits it
    # the cancel flow re-reads the booking, so it sees version 2 and proceeds on the CURRENT data
    assert "Booking cancelled" in say("yes")
    assert [h["action"] for h in store.history(bid)] == ["created", "modified", "cancelled"]


# ---------- the app: logging, outages, restarts ----------

@pytest.fixture
def app_factory(tmp_path, monkeypatch):
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:
        pytest.skip(f"embedding model not available: {type(error).__name__}")
    from streamlit.testing.v1 import AppTest

    import storage
    url = f"sqlite:///{tmp_path / 'app.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.delenv("DAILY_DISH_VERIFY", raising=False)
    old = os.getcwd()
    os.chdir(ROOT)

    def build():
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception, [e.value for e in at.exception]
        return at

    build.store = storage.get_store(url)
    yield build
    os.chdir(old)


def say(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    message = at.chat_message[-1]
    return " ".join(m.value for m in message.markdown)


def test_thumbs_feedback_lands_in_the_database(app_factory):
    at = app_factory()
    say(at, "do you accept upi?")
    at.get("feedback")[-1].set_value(1).run()
    rows = app_factory.store.feedback_rows()
    assert len(rows) == 1 and rows[0]["question"] == "do you accept upi?"
    assert rows[0]["feedback"] == "thumbs_up" and "payment methods" in rows[0]["answer"]


def test_complaints_are_kept_for_the_manager_but_other_messages_are_not(app_factory):
    at = app_factory()
    say(at, "the food was cold and the waiter was rude")
    say(at, "hello")
    say(at, "do you accept upi?")
    assert [r["message"] for r in app_factory.store.complaint_rows()] == ["the food was cold and the waiter was rude"]


def test_a_booking_survives_a_restart_and_can_still_be_cancelled(app_factory):
    first = app_factory()
    say(first, "Book a table for 4 kal raat 8 baje under the name Anuj Sawant, 98765 43210")
    say(first, "no")
    confirmation = say(first, "yes")
    import re
    booking_id = re.search(r"DD-[0-9A-F]{6}", confirmation).group(0)

    import storage
    url = os.environ["DATABASE_URL"]
    storage._stores.pop(storage.normalize_url(url), None)     # forget the process-wide store: a "restart"
    second = app_factory()                                     # a new session on a freshly opened database
    say(second, f"cancel my booking {booking_id} 9876543210")
    assert "Booking cancelled" in say(second, "yes")
    assert [h["action"] for h in storage.get_store(url).history(booking_id)] == ["created", "cancelled"]


def test_when_the_database_is_down_bookings_say_so_and_everything_else_keeps_working(app_factory, monkeypatch):
    from sqlalchemy.exc import OperationalError

    import booking_management
    import reservation
    import storage

    def down(*args, **kwargs):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    at = app_factory()
    for module in (storage, reservation, booking_management):
        monkeypatch.setattr(module, "get_store", down)

    reply = say(at, "book a table for 4 kal raat 8 baje")
    assert "temporarily unavailable" in reply and "contact the restaurant" in reply and "1234 5678" not in reply
    assert at.session_state.reservation.stage == "idle"       # no half-finished booking left behind
    assert "payment methods" in say(at, "do you accept upi?")             # the FAQ is unaffected
    assert "Veg" in say(at, "Show me veg starters under ₹250")          # the menu is unaffected too
    reply = say(at, "cancel my booking")
    assert "temporarily unavailable" in reply
    assert "Namaste" in say(at, "hello")                       # and so is small talk (feedback/complaint logging also fails silently)
    say(at, "the food was cold")                               # logging a complaint while the DB is down must not crash the reply
