"""Unit tests for reservation.py (no Streamlit, no model needed)."""

import sys
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reservation import (  # noqa: E402
    ReservationState,
    extract_date,
    extract_party,
    extract_phone,
    extract_slots,
    extract_time,
    handle_message,
    is_reservation_query,
    nearest_slots,
)

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=IST)  # a Friday, noon
TODAY = NOW.date()


# ---------- intent ----------

@pytest.mark.parametrize(
    "text",
    [
        "Can I reserve a table?",
        "Book a table for 4 tomorrow",
        "I want to make a reservation",
        "do you have a table for 6 on saturday",
        "kal ke liye table book karna hai",
        "I need a table for two",
    ],
)
def test_booking_intent(text):
    assert is_reservation_query(text)


@pytest.mark.parametrize(
    "text",
    [
        "Do I need a reservation?",
        "What are your opening hours?",
        "Do you have parking available?",
        "What is the largest party size?",
        "Show me veg starters under ₹250",
    ],
)
def test_not_booking_intent(text):
    assert not is_reservation_query(text)


# ---------- dates ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("tomorrow", date(2026, 11, 28)),
        ("kal", date(2026, 11, 28)),
        ("aaj", TODAY),
        ("tonight", TODAY),
        ("parso", date(2026, 11, 29)),
        ("day after tomorrow", date(2026, 11, 29)),
        ("saturday", date(2026, 11, 28)),
        ("this friday", TODAY),
        ("next friday", date(2026, 12, 4)),
        ("25 dec", date(2026, 12, 25)),
        ("25th december", date(2026, 12, 25)),
        ("december 25", date(2026, 12, 25)),
        ("5/12", date(2026, 12, 5)),         # day-first: 5 December
        ("05-12-2026", date(2026, 12, 5)),
        ("2 jan", date(2027, 1, 2)),         # already passed this year -> next
    ],
)
def test_dates(text, expected):
    assert extract_date(text, TODAY, None)[0] == expected


def test_bare_day_of_month_only_when_expected():
    assert extract_date("30", TODAY, "date")[0] == date(2026, 11, 30)
    assert extract_date("30", TODAY, None)[0] is None
    assert extract_date("5", TODAY, "date")[0] == date(2026, 12, 5)  # 5th passed


# ---------- times ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("8pm", time(20, 0)),
        ("8:30 pm", time(20, 30)),
        ("8.30pm", time(20, 30)),
        ("1 pm", time(13, 0)),
        ("20:30", time(20, 30)),
        ("at 8", time(20, 0)),            # bare 8 -> pm because 8 am is closed
        ("at 1", time(13, 0)),            # lunch
        ("8 baje", time(20, 0)),
        ("8 baje raat", time(20, 0)),
        ("1 baje dopahar", time(13, 0)),
        ("12 baje raat", time(0, 0)),     # midnight, not noon
        ("noon", time(12, 0)),
    ],
)
def test_times(text, expected):
    assert extract_time(text, None)[0] == expected


def test_bare_time_only_when_expected():
    assert extract_time("8", "time")[0] == time(20, 0)
    assert extract_time("8", None)[0] is None


# ---------- party size ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("table for 4", 4),
        ("4 people", 4),
        ("5 members", 5),
        ("family of six", 6),
        ("party of 10", 10),
        ("we are 3", 3),
        ("4 adults and 2 kids", 6),
        ("2 log", 2),
    ],
)
def test_party(text, expected):
    assert extract_party(text, None)[0] == expected


def test_time_is_not_mistaken_for_party_size():
    found, _ = extract_slots("table for 8pm", None, NOW)
    assert found.get("time") == time(20, 0) and "party_size" not in found


# ---------- phone ----------

@pytest.mark.parametrize(
    "text",
    ["9876543210", "+91 98765 43210", "91-98765-43210", "098765 43210", "98765 43210"],
)
def test_valid_phones(text):
    phone, _, invalid = extract_phone(text)
    assert phone == "+91 98765 43210" and not invalid


@pytest.mark.parametrize("bad", ["987654321", "1234567890", "5551234567", "+91 12345 67890"])
def test_invalid_phones(bad):
    phone, _, invalid = extract_phone(bad)
    assert phone is None and invalid


def test_date_is_not_mistaken_for_phone():
    phone, _, invalid = extract_phone("25-12-2026")
    assert phone is None and not invalid


# ---------- one-shot message ----------

def test_hinglish_one_shot():
    found, problems = extract_slots(
        "Book a table for 4 kal raat 8 baje under the name Anuj, 98765 43210",
        None, NOW,
    )
    assert problems == []
    assert found["party_size"] == 4
    assert found["date"] == date(2026, 11, 28)
    assert found["time"] == time(20, 0)
    assert found["name"] == "Anuj"
    assert found["phone"] == "+91 98765 43210"


def test_extras_detected():
    found, _ = extract_slots(
        "birthday dinner on saturday, jain food, outdoor seating", None, NOW
    )
    assert found["occasion"] == "Birthday"
    assert found["diet"] == "Jain / no onion-garlic"
    assert found["seating"] == "Outdoor"
    assert found["meal_hint"] == "Dinner"


# ---------- hours ----------

def test_nearest_slots_for_afternoon_gap():
    assert nearest_slots(time(17, 0)) == [time(15, 0), time(19, 0)]


# ---------- full conversations ----------

@pytest.fixture
def chat(store):
    state = ReservationState()

    def say(text, now=NOW):
        return handle_message(state, text, now, store=store)

    say.state, say.store = state, store
    return say


def test_full_booking_flow(chat):
    r = chat("Can I reserve a table?")
    assert "How many guests" in r

    assert "Which date" in chat("4")
    assert "What time" in chat("kal")
    r = chat("8")  # bare number -> 8 pm
    assert "name" in r.lower()
    assert "mobile" in chat("anuj sawant").lower()

    r = chat("12345")  # invalid
    assert "valid Indian mobile" in r

    r = chat("+91 98765 43210")
    assert "special request" in r.lower()

    r = chat("birthday, need a cake please")
    assert "confirm your booking" in r
    assert "Saturday, 28 Nov 2026" in r and "8:00 pm" in r
    assert "Birthday" in r and "Anuj Sawant" in r

    r = chat("yes")
    assert "Booking confirmed" in r and "DD-" in r
    assert chat.state.stage == "idle"

    rows = chat.store.all_bookings()
    assert len(rows) == 1
    assert rows[0]["guests"] == 4 and rows[0]["time"] == "20:00"
    assert rows[0]["phone"] == "+91 98765 43210"
    assert rows[0]["status"] == "confirmed" and rows[0]["booking_id"] in r
    assert [h["action"] for h in chat.store.history()] == ["created"]


def test_one_shot_skips_to_special_request(chat):
    r = chat("Book a table for 4 kal raat 8 baje under the name Anuj, 9876543210")
    assert "special request" in r.lower()
    r = chat("no")
    assert "confirm your booking" in r


def test_change_during_confirmation(chat):
    chat("book a table for 4 tomorrow at 8pm, name is Riya, 9876543210")
    chat("no")
    r = chat("make it 6 people")
    assert "Guests: **6**" in r
    r = chat("9 pm")
    assert "9:00 pm" in r


def test_closed_hours_suggests_nearest(chat):
    r = chat("book a table for 2 tomorrow at 5pm")
    assert "can't seat guests at 5:00 pm" in r
    assert "3:00 pm" in r and "7:00 pm" in r
    assert "What time" in r  # asks again


def test_past_far_and_same_day_dates(chat):
    r = chat("book a table for 2 on 20/11/2026")
    assert "has already passed" in r and "Which date" in r

    chat.state.reset()
    r = chat("book a table for 2 on 20 nov")  # rolls to 2027 -> too far ahead
    assert "60 days" in r

    chat.state.reset()
    r = chat("book a table for 2 today at 12:30 pm")
    assert "notice" in r  # only 30 min away from noon


def test_party_too_large(chat):
    r = chat("book a table for 20 people")
    assert "contact the restaurant" in r and "coordinator" not in r and "How many guests" in r


def test_capacity_full(chat):
    replies = []
    for _ in range(4):  # 12 + 12 + 12 = 36 fits in 40, the 4th does not
        replies.append(chat("book a table for 12 tomorrow at 8pm, name is Aman, 9876543210"))
        if "confirm your booking" in replies[-1] or "special request" in replies[-1]:
            chat("no")
            chat("yes")
    assert all("fully booked" not in r for r in replies[:3])
    assert "fully booked" in replies[3]


def test_cancel_anytime(chat):
    chat("book a table")
    r = chat("actually cancel")
    assert "cancelled" in r and chat.state.stage == "idle"


def test_detour_returns_none_then_continues(chat):
    chat("book a table for 4")
    reply = handle_message(chat.state, "do you have parking?", NOW, store=chat.store)
    assert reply is None
    assert chat.state.stage == "collecting" and chat.state.asked == "date"
    assert "What time" in chat("tomorrow")


def test_meal_hint_shapes_time_question(chat):
    r = chat("dinner for 4 tomorrow")
    assert "What time for dinner" in r
    assert "Lunch" not in r


@pytest.mark.parametrize("reply", ["no", "yes", "ok", "haan"])
def test_non_names_are_not_accepted_as_name(chat, reply):
    chat("book a table for 4 tomorrow at 8pm")
    assert chat.state.asked == "name"
    r = chat(reply)
    assert "name" in r.lower() and "name" not in chat.state.slots
