"""
Move the old CSV files into the database. Safe to run more than once (existing data is skipped).

    python scripts/migrate_csv_to_db.py                      # reservations.csv + feedback_log.csv -> DATABASE_URL
    python scripts/migrate_csv_to_db.py --dry-run            # just report what would be imported
    python scripts/migrate_csv_to_db.py --reservations path/to/reservations.csv --database-url postgresql://...

The CSV files are never modified or deleted; keep them until you have checked the database.
Handles both CSV generations: the original one-row-per-booking file and the later versioned one
(several rows per booking, a `version` column).
"""

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage import Store, database_url  # noqa: E402


def read_reservation_versions(path):
    """CSV -> {booking_id: [version rows, oldest first]} (file order is time order)."""
    versions = OrderedDict()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["updated_at"] = row.get("updated_at") or row.get("created_at", "")
            versions.setdefault(row["booking_id"], []).append(row)
    return versions


def read_feedback(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            confidence = r.get("confidence", "")
            rows.append({"created_at": r["timestamp"], "question": r["question"], "answer": r["answer"],
                         "confidence": float(confidence) if confidence not in ("", None) else None,
                         "feedback": r["feedback"]})
    return rows


def migrate(store, reservations=None, feedback=None, dry_run=False):
    """-> dict of counts. Importable so it can be tested."""
    report = {"bookings_imported": 0, "bookings_skipped": 0, "versions": 0, "feedback_imported": 0, "feedback_total": 0}
    if reservations and Path(reservations).exists():
        for versions in read_reservation_versions(reservations).values():
            if dry_run:
                exists = store.get_booking(versions[0]["booking_id"]) is not None
                report["bookings_skipped" if exists else "bookings_imported"] += 1
                continue
            if store.import_booking_versions(versions):
                report["bookings_imported"] += 1
                report["versions"] += len(versions)
            else:
                report["bookings_skipped"] += 1
    if feedback and Path(feedback).exists():
        rows = read_feedback(feedback)
        report["feedback_total"] = len(rows)
        if not dry_run:
            report["feedback_imported"] = store.import_feedback(rows)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reservations", default=str(ROOT / "reservations.csv"))
    ap.add_argument("--feedback", default=str(ROOT / "feedback_log.csv"))
    ap.add_argument("--database-url", default=None, help="default: DATABASE_URL, else the local SQLite file")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    url = args.database_url or database_url()
    shown = url.split("@")[-1] if "@" in url else url        # never print credentials
    print(f"database: {shown}{'  (dry run, nothing written)' if args.dry_run else ''}")
    store = Store(url)
    report = migrate(store, args.reservations, args.feedback, args.dry_run)
    for key, value in report.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
