"""The database layer, on every available backend (SQLite always, Postgres when configured)."""

import csv
import sys
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import storage  # noqa: E402
from storage import Conflict, NotFound, SlotFull, Store, normalize_url  # noqa: E402

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
CAP, DINING = 40, 90


def fields(**kw):
    base = dict(name="Anuj Sawant", phone="+91 98765 43210", guests=4, date="2026-11-28", time="20:00")
    return {**base, **kw}


def book(store, **kw):
    return store.create_booking(fields(**kw), NOW, CAP, DINING)


# ---------- basics ----------

def test_create_and_read_back(store):
    bid = book(store, seating="Outdoor", notes="birthday, jain food")
    row = store.get_booking(bid)
    assert bid.startswith("DD-") and len(bid) == 9
    assert (row["name"], row["guests"], row["date"], row["time"], row["status"], row["version"]) == (
        "Anuj Sawant", 4, "2026-11-28", "20:00", "confirmed", 1)
    assert row["seating"] == "Outdoor" and row["notes"] == "birthday, jain food" and row["diet"] == ""
    assert store.get_booking("DD-NOPE00") is None


def test_lookup_by_phone_orders_by_date_and_time(store):
    book(store, date="2026-11-30", time="20:00")
    book(store, date="2026-11-28", time="21:00")
    book(store, date="2026-11-28", time="19:30")
    book(store, phone="+91 91234 56789", name="Someone Else")
    mine = store.bookings_for_phone("+91 98765 43210")
    assert [(r["date"], r["time"]) for r in mine] == [("2026-11-28", "19:30"), ("2026-11-28", "21:00"), ("2026-11-30", "20:00")]


def test_schema_is_versioned_and_migrate_is_idempotent(store):
    assert store.schema_versions() == [1, 2]
    store.migrate()
    store.migrate()
    assert store.schema_versions() == [1, 2]


def test_database_constraints_reject_nonsense_and_are_not_mistaken_for_id_collisions(store):
    from sqlalchemy.exc import IntegrityError
    with pytest.raises(IntegrityError):           # not swallowed into "could not allocate a booking id"
        book(store, guests=0)
    assert store.all_bookings() == []


# ---------- capacity ----------

def test_capacity_counts_the_dining_window_only(store):
    book(store, guests=30, time="20:00")
    assert store.covers("2026-11-28", "20:00", DINING) == 30
    assert store.covers("2026-11-28", "21:00", DINING) == 30     # 60 min apart: still overlapping
    assert store.covers("2026-11-28", "21:30", DINING) == 0      # 90 min apart: table is free again
    assert store.covers("2026-11-29", "20:00", DINING) == 0      # another day
    with pytest.raises(SlotFull) as full:
        book(store, guests=11, time="20:30")
    assert (full.value.used, full.value.capacity) == (30, 40)
    book(store, guests=10, time="20:30")                          # exactly full is fine


def test_a_rejected_booking_leaves_no_trace(store):
    book(store, guests=38)
    with pytest.raises(SlotFull):
        book(store, guests=5)
    assert len(store.all_bookings()) == 1 and len(store.history()) == 1


# ---------- changing and cancelling ----------

def test_update_bumps_the_version_and_keeps_history(store):
    bid = book(store)
    new = store.update_booking(bid, {"guests": 6, "time": "21:00"}, NOW, 1, capacity=CAP, dining_minutes=DINING)
    assert (new["version"], new["guests"], new["time"]) == (2, 6, "21:00")
    now_row = store.get_booking(bid)
    assert (now_row["version"], now_row["guests"], now_row["time"]) == (2, 6, "21:00")
    assert [(h["version"], h["action"], h["guests"], h["time"]) for h in store.history(bid)] == [
        (1, "created", 4, "20:00"), (2, "modified", 6, "21:00")]


def test_cancel_keeps_the_row_and_frees_the_capacity(store):
    bid = book(store, guests=30)
    store.cancel_booking(bid, NOW, 1)
    assert store.get_booking(bid)["status"] == "cancelled"
    assert store.covers("2026-11-28", "20:00", DINING) == 0
    assert [h["action"] for h in store.history(bid)] == ["created", "cancelled"]
    book(store, guests=40)                                         # the freed seats are bookable


def test_a_stale_version_is_a_conflict_not_an_overwrite(store):
    bid = book(store)
    store.update_booking(bid, {"guests": 5}, NOW, 1, capacity=CAP, dining_minutes=DINING)
    with pytest.raises(Conflict):
        store.update_booking(bid, {"guests": 9}, NOW, 1, capacity=CAP, dining_minutes=DINING)   # still thinks v1
    with pytest.raises(Conflict):
        store.cancel_booking(bid, NOW, 1)
    assert store.get_booking(bid)["guests"] == 5


def test_updating_a_missing_booking(store):
    with pytest.raises(NotFound):
        store.update_booking("DD-NOPE00", {"guests": 2}, NOW, 1)


def test_a_booking_does_not_block_its_own_move(store):
    book(store, guests=35, phone="+91 91234 56789", name="Big Group")
    bid = book(store, guests=4)                                    # 39 of 40
    store.update_booking(bid, {"guests": 5}, NOW, 1, capacity=CAP, dining_minutes=DINING)   # 40 of 40: fine
    with pytest.raises(SlotFull):
        store.update_booking(bid, {"guests": 6}, NOW, 2, capacity=CAP, dining_minutes=DINING)
    assert store.get_booking(bid)["guests"] == 5


def test_a_rejected_change_changes_nothing(store):
    book(store, guests=35, phone="+91 91234 56789", name="Big Group")
    bid = book(store, guests=4)
    with pytest.raises(SlotFull):
        store.update_booking(bid, {"guests": 9}, NOW, 1, capacity=CAP, dining_minutes=DINING)
    assert store.get_booking(bid)["version"] == 1 and len(store.history(bid)) == 1


# ---------- concurrency: the point of using a database ----------

def run_threads(n, work):
    results, barrier = [], threading.Barrier(n)

    def target(i):
        barrier.wait()
        try:
            results.append(("ok", work(i)))
        except (SlotFull, Conflict) as error:
            results.append((type(error).__name__, None))

    threads = [threading.Thread(target=target, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results


def test_concurrent_bookings_can_never_overbook_a_slot(store):
    """24 guests-of-4 race for 40 seats at the same time: exactly 10 may win, the rest are told it is full."""
    results = run_threads(24, lambda i: book(store, name=f"Guest {i}", phone=f"+91 9{i:04d} 00000", guests=4))
    outcomes = [r[0] for r in results]
    assert outcomes.count("ok") == 10 and outcomes.count("SlotFull") == 14
    assert store.covers("2026-11-28", "20:00", DINING) == 40
    assert len(store.all_bookings()) == 10 and len(store.history()) == 10


def test_concurrent_edits_of_one_booking_let_exactly_one_win(store):
    bid = book(store, guests=2)
    results = run_threads(12, lambda i: store.update_booking(
        bid, {"guests": 3 + i % 5}, NOW, 1, capacity=CAP, dining_minutes=DINING))
    assert [r[0] for r in results].count("ok") == 1 and [r[0] for r in results].count("Conflict") == 11
    assert store.get_booking(bid)["version"] == 2 and len(store.history(bid)) == 2


def test_concurrent_cancel_and_edit_do_not_both_apply(store):
    bid = book(store, guests=2)

    def work(i):
        if i % 2:
            return store.cancel_booking(bid, NOW, 1)
        return store.update_booking(bid, {"guests": 5}, NOW, 1, capacity=CAP, dining_minutes=DINING)

    results = run_threads(8, work)
    assert [r[0] for r in results].count("ok") == 1
    assert store.get_booking(bid)["version"] == 2


def test_concurrent_moves_into_one_slot_respect_capacity(store):
    # 14 groups of 4 sit in two separate earlier slots (28 seats each, both within capacity)
    ids = [book(store, name=f"G{i}", phone=f"+91 9{i:04d} 11111", guests=4, time="16:00" if i % 2 else "17:30")
           for i in range(14)]
    results = run_threads(14, lambda i: store.update_booking(
        ids[i], {"time": "20:00"}, NOW, 1, capacity=CAP, dining_minutes=DINING))
    assert [r[0] for r in results].count("ok") == 10
    assert store.covers("2026-11-28", "20:00", DINING) <= CAP


# ---------- feedback and complaints ----------

def test_feedback_and_complaints_roundtrip(store):
    store.add_feedback(NOW, "do you accept upi?", "We accept UPI.", 0.59, "thumbs_up")
    store.add_feedback(NOW, "what is the weather", "Sorry", None, "thumbs_down")
    store.add_complaint(NOW, "the food was cold")
    fb = store.feedback_rows()
    assert [(r["question"], r["confidence"], r["feedback"]) for r in fb] == [
        ("do you accept upi?", 0.59, "thumbs_up"), ("what is the weather", None, "thumbs_down")]
    assert [r["message"] for r in store.complaint_rows()] == ["the food was cold"]


# ---------- URLs and the default store ----------

def test_url_normalisation():
    assert normalize_url("postgres://u:p@h:5432/d") == "postgresql+psycopg2://u:p@h:5432/d"
    assert normalize_url("postgresql://u:p@h/d") == "postgresql+psycopg2://u:p@h/d"
    assert normalize_url("sqlite:///x.db") == "sqlite:///x.db"
    assert normalize_url("postgresql+psycopg2://u@h/d") == "postgresql+psycopg2://u@h/d"


def test_database_url_comes_from_the_environment_with_a_sqlite_default():
    assert storage.database_url({}).startswith("sqlite:///") and storage.database_url({}).endswith("dailydish.db")
    assert storage.database_url({"DATABASE_URL": "postgres://u@h/d"}) == "postgresql+psycopg2://u@h/d"
    assert storage.database_url({"DATABASE_URL": "  "}).startswith("sqlite:///")


def test_get_store_returns_one_store_per_url(tmp_path):
    url = f"sqlite:///{tmp_path / 'a.db'}"
    assert storage.get_store(url) is storage.get_store(url)
    assert storage.get_store(url) is not storage.get_store(f"sqlite:///{tmp_path / 'b.db'}")


def test_data_survives_reopening_the_database(tmp_path):
    """The reason for all this: a restart (a new process, a new Store) must not lose bookings."""
    url = f"sqlite:///{tmp_path / 'persist.db'}"
    first = Store(url)
    bid = first.create_booking(fields(), NOW, CAP, DINING)
    first.close()
    reopened = Store(url)
    assert reopened.get_booking(bid)["name"] == "Anuj Sawant"
    assert reopened.schema_versions() == [1, 2]
