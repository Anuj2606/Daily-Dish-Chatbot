"""Cancel / change an existing booking: detection, storage versions, rules and conversations."""

import sys
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from booking_management import (  # noqa: E402
    ManageState,
    cancellation_policy_reply,
    handle_manage_message,
    is_cancel_request,
    is_manage_query,
    is_modify_request,
    is_policy_question,
    mask_phone,
)
from reservation import booked_covers, save_reservation  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=IST)           # a Friday, noon
PHONE = "+91 98765 43210"
TOMORROW, SUNDAY = date(2026, 11, 28), date(2026, 11, 29)


# ---------- detection ----------

@pytest.mark.parametrize("text", [
    "cancel my booking", "I want to cancel my reservation", "please cancel the table for tomorrow",
    "booking cancel karna hai", "table cancel kar do", "cancel DD-1A2B3C", "Cancelled my plans, cancel the booking",
])
def test_cancel_requests(text):
    assert is_cancel_request(text) and is_manage_query(text)


@pytest.mark.parametrize("text", [
    "change my booking time", "can i reschedule", "modify my reservation", "I want to postpone my booking",
    "booking ka time badalna hai", "move my table to sunday", "update my booking DD-1A2B3C", "prepone the reservation",
])
def test_modify_requests(text):
    assert is_modify_request(text) and is_manage_query(text)


@pytest.mark.parametrize("text", ["what is your cancellation policy", "do you charge for cancellation", "refund policy?"])
def test_policy_questions(text):
    assert is_policy_question(text) and is_manage_query(text)


@pytest.mark.parametrize("text", [
    "book a table for 4", "do you have parking?", "I want to cancel my order", "change the spice level",
    "the waiter changed the table cloth", "can i change the dish to less spicy", "what time do you close",
    "move on", "hello", "do you offer delivery", "table for 2 tomorrow",
])
def test_ordinary_messages_do_not_start_a_cancel_or_change(text):
    assert not is_manage_query(text), text


def test_asking_how_to_cancel_starts_the_flow_but_the_policy_gets_a_direct_answer(store):
    assert is_cancel_request("can i cancel my booking?")
    state = ManageState()
    reply = handle_manage_message(state, "what is your cancellation policy", NOW, store=store)
    assert "2 hours" in reply and "contact the restaurant" in reply and "1234 5678" not in reply and state.stage == "idle"


# ---------- storage: versions, not overwrites ----------

def seed(path, name="Anuj Sawant", phone=PHONE, guests=4, d=TOMORROW, t=time(20, 0)):
    return save_reservation({"name": name, "phone": phone, "party_size": guests, "date": d, "time": t}, NOW, path)


def _strings(row):
    return {k: str(v) for k, v in row.items()}


def rows(store):
    """Every version ever written, oldest first, values as strings."""
    return [_strings(r) for r in store.history()]


def latest_rows(store):
    return {r["booking_id"]: _strings(r) for r in store.all_bookings()}


def append_version(store, booking_id, updates, now):
    """Change a booking the way another session would (reads the current version first)."""
    current = store.get_booking(booking_id)
    return store.update_booking(booking_id, updates, now, current["version"],
                                action="cancelled" if updates.get("status") == "cancelled" else "modified")


def test_append_version_keeps_history_and_latest_wins(store):
    path = store
    bid = seed(path)
    new = append_version(path, bid, {"guests": 6}, NOW)
    history = rows(path)
    assert [r["version"] for r in history] == ["1", "2"] and [r["guests"] for r in history] == ["4", "6"]
    assert latest_rows(path)[bid]["guests"] == "6" and new["status"] == "confirmed"


def test_capacity_counts_only_current_versions_and_can_exclude_a_booking(store):
    path = store
    a, b = seed(path, guests=10), seed(path, name="Riya", guests=8)
    assert booked_covers(path, TOMORROW, time(20, 0)) == 18
    assert booked_covers(path, TOMORROW, time(20, 0), exclude_id=a) == 8
    append_version(path, a, {"status": "cancelled"}, NOW)
    assert booked_covers(path, TOMORROW, time(20, 0)) == 8
    append_version(path, b, {"guests": 3}, NOW)
    assert booked_covers(path, TOMORROW, time(20, 0)) == 3     # the old 8 is not double counted


# ---------- cancelling ----------

def chat(path, now=NOW):
    state = ManageState()

    def say(text, **kw):
        return handle_manage_message(state, text, now, store=path, **kw)

    say.state = state
    return say


def test_cancel_with_phone_then_name(store):
    path = store
    bid = seed(path)
    say = chat(path)
    assert "mobile number" in say("cancel my booking")
    assert say.state.ref is None                       # "cancel my booking" itself is never taken as a name
    assert "booking ID" in say("98765 43210")
    r = say("anuj")
    assert bid in r and "cancel" in r.lower() and say.state.stage == "confirm_cancel"
    assert "Booking cancelled" in say("yes")
    assert latest_rows(path)[bid]["status"] == "cancelled"
    assert [x["status"] for x in rows(path)] == ["confirmed", "cancelled"]      # history kept
    assert say.state.stage == "idle"


def test_cancel_with_everything_in_one_message(store):
    path = store
    bid = seed(path)
    say = chat(path)
    r = say(f"please cancel my booking {bid.lower()}, my number is 9876543210")
    assert "Shall I **cancel**" in r
    assert "Booking cancelled" in say("haan")
    assert latest_rows(path)[bid]["status"] == "cancelled"


def test_declining_keeps_the_booking(store):
    path = store
    bid = seed(path)
    say = chat(path)
    say(f"cancel {bid} 9876543210")
    assert "kept" in say("nahi")
    assert latest_rows(path)[bid]["status"] == "confirmed" and len(rows(path)) == 1


def test_cancelling_frees_the_capacity(store):
    path = store
    bid = seed(path, guests=12)
    before = booked_covers(path, TOMORROW, time(20, 0))
    say = chat(path)
    say(f"cancel {bid} 9876543210")
    say("yes")
    assert (before, booked_covers(path, TOMORROW, time(20, 0))) == (12, 0)


def test_wrong_details_get_the_same_vague_answer_whichever_part_is_wrong(store):
    path = store
    bid = seed(path)
    a, b, c = chat(path), chat(path), chat(path)
    ra = a(f"cancel {bid} 9123456789")                    # right ID, wrong phone
    rb = b("cancel my booking 9876543210 under the name Nobody")    # right phone, wrong name
    rc = c(f"cancel DD-FFFFFF 9876543210")                # right phone, unknown ID
    for r in (ra, rb, rc):
        assert "couldn't find a confirmed booking" in r
    strip = lambda r: r.split("(")[0]  # noqa: E731
    assert strip(ra) == strip(rb) == strip(rc)            # nothing reveals which factor was wrong
    assert latest_rows(path)[bid]["status"] == "confirmed"


def test_three_failed_attempts_lock_the_session(store):
    path = store
    bid = seed(path)
    say = chat(path)
    assert "2 tries left" in say(f"cancel {bid} 9123456781")
    assert "1 try left" in say("9123456782 DD-AAAAAA")
    locked = say("9123456783 DD-BBBBBB")
    assert "contact the restaurant" in locked and say.state.locked and say.state.stage == "idle"
    # even with the right details the lock holds for this session
    again = say(f"cancel my booking {bid} 9876543210")
    assert "contact the restaurant" in again and latest_rows(path)[bid]["status"] == "confirmed"


def test_success_resets_the_attempt_counter(store):
    path = store
    bid = seed(path)
    say = chat(path)
    say(f"cancel {bid} 9123456781")
    assert say.state.attempts == 1
    say(f"9876543210 {bid}")
    say("yes")
    assert say.state.attempts == 0 and not say.state.locked


def test_already_cancelled_and_already_over(store):
    path = store
    done = seed(path)
    append_version(path, done, {"status": "cancelled"}, NOW)
    past = seed(path, name="Riya", d=date(2026, 11, 20))
    assert "already been cancelled" in chat(path)(f"cancel {done} 9876543210")
    assert "already over" in chat(path)(f"cancel {past} 9876543210")


def test_too_close_to_the_booking_time_sends_the_guest_to_the_phone(store):
    path = store
    soon = seed(path, d=NOW.date(), t=time(13, 0))          # one hour from NOW; the cutoff is two
    say = chat(path)
    r = say(f"cancel {soon} 9876543210")
    assert "2 hours" in r and "contact the restaurant" in r and "1234 5678" not in r and say.state.stage == "idle"
    assert latest_rows(path)[soon]["status"] == "confirmed"
    exactly = seed(path, name="Riya", d=NOW.date(), t=time(14, 0))    # exactly two hours: allowed
    assert "Shall I **cancel**" in chat(path)(f"cancel {exactly} 9876543210")


def test_several_bookings_ask_which_one(store):
    path = store
    first = seed(path, d=TOMORROW)
    second = seed(path, d=SUNDAY, guests=2)
    say = chat(path)
    r = say("cancel my booking 9876543210 under the name Anuj Sawant")
    assert "more than one" in r and r.index(first) < r.index(second)       # soonest first
    assert "number" in say("hmm")
    assert "Shall I **cancel**" in say("2") and say.state.booking["booking_id"] == second
    say("yes")
    assert latest_rows(path)[second]["status"] == "cancelled" and latest_rows(path)[first]["status"] == "confirmed"


def test_picking_by_booking_id_works_too(store):
    path = store
    first, second = seed(path, d=TOMORROW), seed(path, d=SUNDAY)
    say = chat(path)
    say("cancel my booking 9876543210 under the name Anuj")
    assert say(f"the one with {first}") and say.state.booking["booking_id"] == first


def test_the_booking_changed_by_someone_else_meanwhile_is_not_cancelled_twice(store):
    path = store
    bid = seed(path)
    say = chat(path)
    say(f"cancel {bid} 9876543210")
    append_version(path, bid, {"status": "cancelled"}, NOW)      # cancelled from another session
    assert "already been cancelled" in say("yes")
    assert len(rows(path)) == 2


# ---------- changing ----------

def modify_chat(path, bid):
    say = chat(path)
    r = say(f"change my booking {bid} 9876543210")
    assert "What would you like to change" in r
    return say


def test_change_the_number_of_guests(store):
    path = store
    bid = seed(path)
    say = modify_chat(path, bid)
    r = say("make it 6 people")
    assert "4 → **6**" in r and "Reply **yes**" in r
    assert "Booking updated" in say("yes")
    now = latest_rows(path)[bid]
    assert (now["guests"], now["date"], now["time"], now["version"]) == ("6", "2026-11-28", "20:00", "2")
    assert [x["guests"] for x in rows(path)] == ["4", "6"]


def test_change_date_and_time_together_and_hinglish_phrasing(store):
    path = store
    bid = seed(path)
    say = chat(path)
    say(f"booking ka time badalna hai {bid} 9876543210")
    r = say("parso raat 9 baje")
    assert "Time: 8:00 pm → **9:00 pm**" in r and "Date:" in r
    say("yes")
    now = latest_rows(path)[bid]
    assert (now["date"], now["time"]) == ("2026-11-29", "21:00")


def test_a_change_to_closed_hours_is_refused_with_the_nearest_slots(store):
    path = store
    bid = seed(path)
    say = modify_chat(path, bid)
    r = say("make it 5 pm")
    assert "can't seat guests at 5:00 pm" in r and "3:00 pm" in r and "7:00 pm" in r
    assert say.state.stage == "modify_collect" and say.state.changes == {}
    assert latest_rows(path)[bid]["time"] == "20:00"


def test_capacity_ignores_the_bookings_own_seats_when_it_moves(store):
    path = store
    seed(path, name="Big Group", phone="+91 91234 56789", guests=35)
    bid = seed(path, guests=4)                           # 35 + 4 = 39 of 40
    say = modify_chat(path, bid)
    assert "Reply **yes**" in say("make it 5 people")    # 35 + 5 = 40 fits: its own 4 are not counted twice
    say("no")
    say2 = modify_chat(path, bid)
    r = say2("make it 6 people")                         # 35 + 6 = 41 does not
    assert "fully booked" in r and latest_rows(path)[bid]["guests"] == "4"


def test_the_slot_is_checked_again_when_the_guest_says_yes(store):
    path = store
    bid = seed(path, guests=4)
    say = modify_chat(path, bid)
    say("make it 8 people")                              # fits right now
    seed(path, name="Late Group", phone="+91 91234 56789", guests=34)    # someone books the rest meanwhile
    r = say("yes")
    assert "fully booked" in r and latest_rows(path)[bid]["guests"] == "4"


def test_a_change_that_changes_nothing_is_called_out(store):
    path = store
    bid = seed(path)
    say = modify_chat(path, bid)
    assert "already says" in say("4 people")


def test_changes_inside_the_cutoff_are_not_allowed(store):
    path = store
    soon = seed(path, d=NOW.date(), t=time(13, 0))
    say = chat(path)
    assert "2 hours" in say(f"reschedule my booking {soon} 9876543210")


def test_declining_a_change_leaves_the_booking_alone(store):
    path = store
    bid = seed(path)
    say = modify_chat(path, bid)
    say("make it 6 people")
    assert "nothing was changed" in say("no")
    assert len(rows(path)) == 1


def test_stacking_several_changes_before_confirming(store):
    path = store
    bid = seed(path)
    say = modify_chat(path, bid)
    say("make it 6 people")
    r = say("and move it to sunday")
    assert "4 → **6**" in r and "Date:" in r
    say("yes")
    now = latest_rows(path)[bid]
    assert (now["guests"], now["date"]) == ("6", "2026-11-29")


# ---------- conversation hygiene ----------

def test_exit_words_leave_everything_untouched(store):
    path = store
    bid = seed(path)
    say = chat(path)
    say(f"cancel {bid} 9876543210")
    assert "left your booking as it is" in say("never mind")
    assert say.state.stage == "idle" and latest_rows(path)[bid]["status"] == "confirmed"


def test_side_questions_return_none_and_keep_the_state(store):
    path = store
    bid = seed(path)
    say = chat(path)
    say(f"cancel {bid} 9876543210")
    assert say("do you have parking?") is None
    assert say.state.stage == "confirm_cancel"
    assert "Booking cancelled" in say("yes")


def test_an_invalid_number_is_explained(store):
    path = store
    say = chat(path)
    assert "valid Indian mobile number" in say("cancel my booking, number 12345678901")


def test_mask_phone_and_policy_text_come_from_config():
    assert mask_phone(PHONE) == "+91 XXXXX 43210"
    assert "2 hours" in cancellation_policy_reply()
    one = cancellation_policy_reply({"change_cutoff_min": 60})                    # uses the supplied config
    assert "1 hour before" in one and "1 hours" not in one


@pytest.mark.parametrize("sep", [" ", "  ", ", "])
@pytest.mark.parametrize("bid_tail", ["91", "698D91", "123491"])
def test_booking_id_ending_in_91_is_not_eaten_by_the_phone_parser(store, bid_tail, sep):
    """'DD-698D91 9876543210': the phone parser used to read '91 9876543210' as +91 and swallow the ID's tail."""
    bid = seed(store)
    row = store.get_booking(bid)
    fake_id = "DD-" + ("000000" + bid_tail)[-6:]
    from sqlalchemy import text as sql
    with store.engine.begin() as conn:
        for table in ("bookings", "booking_events"):
            conn.execute(sql(f"UPDATE {table} SET booking_id = :n WHERE booking_id = :o"), {"n": fake_id, "o": bid})
    assert row
    say = chat(store)
    reply = say(f"cancel {fake_id}{sep}9876543210")
    assert "couldn't find" not in reply and "booking ID" not in reply.split("?")[0]
    assert fake_id in reply or "cancel" in reply.lower()
