"""CSV -> database migration: both CSV generations, idempotent, dry run, no data loss."""

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import migrate_csv_to_db as mig  # noqa: E402

OLD_HEADER = ["booking_id", "created_at", "name", "phone", "guests", "date", "time", "seating", "occasion", "diet",
              "notes", "status"]
NEW_HEADER = OLD_HEADER + ["updated_at", "version"]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def booking(bid, **kw):
    base = {"booking_id": bid, "created_at": "2026-11-20T10:00:00+05:30", "name": "Anuj Sawant",
            "phone": "+91 98765 43210", "guests": "4", "date": "2026-11-28", "time": "20:00", "seating": "",
            "occasion": "Birthday", "diet": "", "notes": "cake please", "status": "confirmed"}
    return {**base, **kw}


@pytest.fixture
def old_csv(tmp_path):
    path = tmp_path / "old.csv"
    write_csv(path, OLD_HEADER, [booking("DD-AAA111"), booking("DD-BBB222", name="Riya", guests="2")])
    return path


@pytest.fixture
def versioned_csv(tmp_path):
    path = tmp_path / "versioned.csv"
    write_csv(path, NEW_HEADER, [
        booking("DD-CCC333", version="1", updated_at="2026-11-20T10:00:00+05:30"),
        booking("DD-DDD444", name="Riya", version="1", updated_at="2026-11-20T11:00:00+05:30"),
        booking("DD-CCC333", guests="6", version="2", updated_at="2026-11-21T09:00:00+05:30"),
        booking("DD-CCC333", guests="6", status="cancelled", version="3", updated_at="2026-11-22T09:00:00+05:30"),
    ])
    return path


def test_original_one_row_per_booking_files_are_imported(store, old_csv):
    report = mig.migrate(store, reservations=old_csv)
    assert (report["bookings_imported"], report["bookings_skipped"], report["versions"]) == (2, 0, 2)
    row = store.get_booking("DD-AAA111")
    assert (row["name"], row["guests"], row["status"], row["version"], row["occasion"], row["notes"]) == (
        "Anuj Sawant", 4, "confirmed", 1, "Birthday", "cake please")
    assert [h["action"] for h in store.history("DD-AAA111")] == ["created"]


def test_versioned_files_keep_every_version_and_the_latest_wins(store, versioned_csv):
    report = mig.migrate(store, reservations=versioned_csv)
    assert (report["bookings_imported"], report["versions"]) == (2, 4)
    now = store.get_booking("DD-CCC333")
    assert (now["status"], now["guests"], now["version"]) == ("cancelled", 6, 3)
    assert [(h["version"], h["action"], h["guests"]) for h in store.history("DD-CCC333")] == [
        (1, "created", 4), (2, "modified", 6), (3, "cancelled", 6)]
    assert store.get_booking("DD-DDD444")["version"] == 1


def test_running_the_migration_twice_adds_nothing(store, old_csv, versioned_csv):
    mig.migrate(store, reservations=old_csv)
    mig.migrate(store, reservations=versioned_csv)
    before = (len(store.all_bookings()), len(store.history()))
    again = mig.migrate(store, reservations=old_csv)
    again2 = mig.migrate(store, reservations=versioned_csv)
    assert (again["bookings_imported"], again["bookings_skipped"]) == (0, 2)
    assert (again2["bookings_imported"], again2["bookings_skipped"]) == (0, 2)
    assert (len(store.all_bookings()), len(store.history())) == before == (4, 6)


def test_dry_run_reports_but_writes_nothing(store, old_csv):
    report = mig.migrate(store, reservations=old_csv, dry_run=True)
    assert report["bookings_imported"] == 2 and store.all_bookings() == []


def test_imported_bookings_behave_like_native_ones(store, old_csv):
    """A migrated booking can be changed and counts toward capacity like any other."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = datetime(2026, 11, 27, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    mig.migrate(store, reservations=old_csv)
    assert store.covers("2026-11-28", "20:00", 90) == 6
    store.update_booking("DD-AAA111", {"guests": 8}, now, 1, capacity=40, dining_minutes=90)
    assert store.covers("2026-11-28", "20:00", 90) == 10
    assert [h["version"] for h in store.history("DD-AAA111")] == [1, 2]


def test_feedback_is_imported_once(store, tmp_path):
    path = tmp_path / "feedback_log.csv"
    write_csv(path, ["timestamp", "question", "answer", "confidence", "feedback"], [
        {"timestamp": "2026-11-20T10:00:00", "question": "do you accept upi?", "answer": "We accept UPI.",
         "confidence": "0.59", "feedback": "thumbs_up"},
        {"timestamp": "2026-11-20T10:05:00", "question": "weather?", "answer": "Sorry", "confidence": "",
         "feedback": "thumbs_down"},
    ])
    first = mig.migrate(store, feedback=path)
    second = mig.migrate(store, feedback=path)
    assert (first["feedback_imported"], second["feedback_imported"], second["feedback_total"]) == (2, 0, 2)
    rows = store.feedback_rows()
    assert [(r["question"], r["confidence"], r["feedback"]) for r in rows] == [
        ("do you accept upi?", 0.59, "thumbs_up"), ("weather?", None, "thumbs_down")]


def test_missing_files_are_not_an_error(store, tmp_path):
    report = mig.migrate(store, reservations=tmp_path / "nope.csv", feedback=tmp_path / "nada.csv")
    assert report["bookings_imported"] == 0 and report["feedback_total"] == 0


def test_credentials_are_never_printed(tmp_path, capsys, monkeypatch):
    db = tmp_path / "x.db"
    monkeypatch.setattr(sys, "argv", ["migrate", "--reservations", str(tmp_path / "none.csv"),
                                      "--feedback", str(tmp_path / "none2.csv"),
                                      "--database-url", f"sqlite:///{db}"])
    mig.main()
    assert "sqlite" in capsys.readouterr().out
