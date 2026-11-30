"""
Database layer for bookings, feedback and complaints.

One API, two backends, chosen by a URL:
    DATABASE_URL=postgresql://user:pass@host:5432/dbname    production (Neon, Supabase, RDS, ...)
    (unset)                                                  SQLite file `dailydish.db` next to the app

Why a database instead of CSV files
    * Streamlit Cloud (and most hosts) wipe the local disk on restart; CSV bookings vanish.
      Point DATABASE_URL at an external Postgres and they survive.
    * Writes are transactional. A CSV append has no isolation: two guests could both pass the
      capacity check and both be saved (overbooking). Here the check and the insert happen in
      ONE transaction, serialised per date (SQLite: BEGIN IMMEDIATE; Postgres: advisory lock).
    * Changes carry a version number (optimistic concurrency), so two people editing the same
      booking cannot silently overwrite each other.

Tables
    bookings         current state, one row per booking
    booking_events   one snapshot per change (created / modified / cancelled): the audit trail
    feedback         thumbs up/down on answers
    complaints       messages the bot classified as complaints
    schema_version   which migrations have run

The storage layer enforces only what must be atomic (capacity, versions). Business rules
(opening hours, notice, cutoffs) stay in reservation.py / booking_management.py.
"""

import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    inspect,
    event,
    insert,
    select,
    text,
    func,
    or_,
    and_,
    update,
)
from sqlalchemy.exc import IntegrityError

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent / "dailydish.db"

# ============================================================
# SCHEMA
# ============================================================

metadata = MetaData()

_SNAPSHOT = [
    Column("name", String(120), nullable=False),
    Column("phone", String(20), nullable=False),
    Column("guests", Integer, nullable=False),
    Column("date", String(10), nullable=False),    # ISO yyyy-mm-dd (portable, sorts correctly)
    Column("time", String(5), nullable=False),     # HH:MM
    Column("seating", String(40), nullable=False, default=""),
    Column("occasion", String(40), nullable=False, default=""),
    Column("diet", String(60), nullable=False, default=""),
    Column("notes", Text, nullable=False, default=""),
    Column("status", String(12), nullable=False),
    Column("notify_channel", String(10), nullable=False, default="sms"),   # sms | whatsapp | none
]
SNAPSHOT_FIELDS = [c.name for c in _SNAPSHOT]


def _snapshot_columns():
    return [Column(c.name, c.type, nullable=c.nullable, default=c.default) for c in _SNAPSHOT]


bookings = Table(
    "bookings", metadata,
    Column("booking_id", String(16), primary_key=True),
    Column("version", Integer, nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
    *_snapshot_columns(),
    CheckConstraint("guests > 0", name="ck_bookings_guests"),
    CheckConstraint("status IN ('confirmed', 'cancelled')", name="ck_bookings_status"),
)

booking_events = Table(
    "booking_events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("booking_id", String(16), nullable=False, index=True),
    Column("version", Integer, nullable=False),
    Column("action", String(12), nullable=False),   # created | modified | cancelled
    Column("at", String(40), nullable=False),
    *_snapshot_columns(),
    UniqueConstraint("booking_id", "version", name="uq_event_booking_version"),
)

feedback = Table(
    "feedback", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", String(40), nullable=False),
    Column("question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    Column("confidence", Float, nullable=True),
    Column("feedback", String(16), nullable=False),   # thumbs_up | thumbs_down
)

complaints = Table(
    "complaints", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", String(40), nullable=False),
    Column("message", Text, nullable=False),
)

outbox = Table(
    "outbox", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", String(40), nullable=False),         # UTC, ISO
    Column("send_after", String(40), nullable=False),         # UTC, ISO: when it becomes due (also the retry time)
    Column("booking_id", String(16), nullable=True, index=True),
    Column("kind", String(16), nullable=False),               # confirmation | modified | cancelled | reminder
    Column("channel", String(10), nullable=False),            # sms | whatsapp
    Column("to_phone", String(20), nullable=False, index=True),   # E.164
    Column("body", Text, nullable=False),
    Column("variables", Text, nullable=True),                 # JSON, for provider-side templates
    Column("status", String(12), nullable=False),             # pending | sending | sent | failed | cancelled | suppressed
    Column("attempts", Integer, nullable=False, default=0),
    Column("locked_until", String(40), nullable=True),        # lease while a worker is sending it
    Column("last_error", Text, nullable=True),
    Column("provider", String(20), nullable=True),
    Column("provider_message_id", String(80), nullable=True),
    Column("sent_at", String(40), nullable=True),
    Column("dedupe_key", String(80), nullable=False, unique=True),   # one message per booking version/kind/channel
    CheckConstraint("status IN ('pending','sending','sent','failed','cancelled','suppressed')", name="ck_outbox_status"),
)
schema_version = Table(
    "schema_version", metadata,
    Column("version", Integer, primary_key=True),
    Column("applied_at", String(40), nullable=False),
)

from sqlalchemy import Index  # noqa: E402

Index("ix_bookings_phone", bookings.c.phone)
Index("ix_bookings_date", bookings.c.date)
Index("ix_bookings_status", bookings.c.status)

# ============================================================
# ERRORS
# ============================================================


class SlotFull(Exception):
    """The requested time slot cannot take these guests."""

    def __init__(self, used, capacity):
        super().__init__(f"slot full: {used} already seated, capacity {capacity}")
        self.used, self.capacity = used, capacity


class Conflict(Exception):
    """The booking changed since it was read (someone else got there first)."""


class NotFound(Exception):
    """No booking with this id."""


# ============================================================
# HELPERS
# ============================================================

def normalize_url(url):
    """Accept the URL shapes hosts hand out (postgres://, postgresql://) and pick the driver."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


def database_url(environ=None):
    import os

    environ = os.environ if environ is None else environ
    url = environ.get("DATABASE_URL", "").strip()
    return normalize_url(url) if url else f"sqlite:///{DEFAULT_SQLITE_PATH}"


def _minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _utc(moment):
    """Outbox times are stored in UTC so that comparing the text of two times always orders them correctly."""
    if isinstance(moment, str):
        return moment
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _stamp(now):
    return now.isoformat(timespec="seconds") if isinstance(now, datetime) else str(now)


def _make_engine(url):
    kwargs = {"pool_pre_ping": True}
    sqlite = url.startswith("sqlite")
    if sqlite:
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, **kwargs)
    if sqlite:
        # SQLAlchemy's documented recipe for real transaction control on pysqlite: take the
        # write lock when a transaction BEGINS, so check-then-insert is serialised across threads
        # and processes.
        @event.listens_for(engine, "connect")
        def _connect(dbapi_connection, _record):
            dbapi_connection.isolation_level = None
            dbapi_connection.execute("PRAGMA journal_mode=WAL")

        @event.listens_for(engine, "begin")
        def _begin(conn):
            conn.exec_driver_sql("BEGIN IMMEDIATE")
    return engine


# ============================================================
# MIGRATIONS
# ============================================================

_V1_TABLES = [bookings, booking_events, feedback, complaints, schema_version]


def _migration_1(engine):
    metadata.create_all(engine, tables=_V1_TABLES)   # idempotent: only creates what is missing


def _migration_2(engine):
    """Notifications: the outbox table, and each booking's preferred channel (older databases lack the column)."""
    with engine.begin() as conn:
        for table in ("bookings", "booking_events"):
            columns = {c["name"] for c in inspect(conn).get_columns(table)}
            if "notify_channel" not in columns:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN notify_channel VARCHAR(10) NOT NULL DEFAULT 'sms'"))
    metadata.create_all(engine, tables=[outbox])


MIGRATIONS = {1: _migration_1, 2: _migration_2}


# ============================================================
# THE STORE
# ============================================================

class Store:
    def __init__(self, url=None, migrate=True):
        self.url = normalize_url(url) if url else database_url()
        self.engine = _make_engine(self.url)
        if migrate:
            self.migrate()

    # ---------- lifecycle ----------
    @property
    def dialect(self):
        return self.engine.dialect.name

    def migrate(self):
        """Apply any migrations that have not run yet, in order."""
        metadata.create_all(self.engine, tables=[schema_version])
        with self.engine.begin() as conn:
            done = {r[0] for r in conn.execute(select(schema_version.c.version))}
        for version in sorted(MIGRATIONS):
            if version in done:
                continue
            MIGRATIONS[version](self.engine)
            try:
                with self.engine.begin() as conn:
                    conn.execute(insert(schema_version).values(
                        version=version, applied_at=datetime.now().isoformat(timespec="seconds")))
            except IntegrityError:   # another process applied it at the same moment
                pass

    def schema_versions(self):
        with self.engine.begin() as conn:
            return sorted(r[0] for r in conn.execute(select(schema_version.c.version)))

    def close(self):
        self.engine.dispose()

    def _truncate_all(self):
        """Test helper: empty every data table."""
        with self.engine.begin() as conn:
            for table in (outbox, booking_events, bookings, feedback, complaints):
                conn.execute(table.delete())

    # ---------- locking ----------
    def _lock_date(self, conn, date_iso):
        """
        Serialise capacity decisions for one date. SQLite already holds the write lock for the
        whole transaction (BEGIN IMMEDIATE); Postgres needs an explicit advisory lock, released
        automatically at commit/rollback.
        """
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"slot:{date_iso}"})

    @staticmethod
    def _covers_in(conn, date_iso, hhmm, dining_minutes, exclude_id=None):
        query = select(bookings.c.booking_id, bookings.c.guests, bookings.c.time).where(
            bookings.c.date == date_iso, bookings.c.status == "confirmed")
        total = 0
        for booking_id, guests, other in conn.execute(query):
            if booking_id != exclude_id and abs(_minutes(other) - _minutes(hhmm)) < dining_minutes:
                total += guests
        return total

    # ---------- bookings ----------
    def covers(self, date_iso, hhmm, dining_minutes, exclude_id=None):
        """Guests seated within the dining window around `hhmm` (current, confirmed bookings only)."""
        with self.engine.begin() as conn:
            return self._covers_in(conn, date_iso, hhmm, dining_minutes, exclude_id)

    def create_booking(self, fields, now, capacity, dining_minutes, outbox=None, daily_cap=None):
        """
        Save a booking IF the slot can take it, atomically. Raises SlotFull otherwise.
        `fields`: name, phone, guests, date (ISO), time ("HH:MM") and optional seating/occasion/diet/notes/notify_channel.
        `outbox`: optional callable(row) -> [message dicts]; the messages are queued IN THE SAME TRANSACTION,
        so a crash can neither lose a notification nor send one for a booking that was rolled back.
        """
        for _ in range(5):   # a primary-key collision on a random id is astronomically unlikely, but handled
            booking_id = "DD-" + uuid.uuid4().hex[:6].upper()
            stamp = _stamp(now)
            row = {"booking_id": booking_id, "version": 1, "created_at": stamp, "updated_at": stamp,
                   "seating": "", "occasion": "", "diet": "", "notes": "", "notify_channel": "sms",
                   **fields, "status": "confirmed"}
            try:
                with self.engine.begin() as conn:
                    self._lock_date(conn, row["date"])
                    used = self._covers_in(conn, row["date"], row["time"], dining_minutes)
                    if used + row["guests"] > capacity:
                        raise SlotFull(used, capacity)
                    conn.execute(insert(bookings).values(**row))
                    conn.execute(insert(booking_events).values(**self._event(row, "created", stamp)))
                    for message in (outbox(row) if outbox else []):
                        self._enqueue(conn, message, now, daily_cap)
                return booking_id
            except IntegrityError:
                if self.get_booking(booking_id) is None:
                    raise          # a real constraint violation (e.g. zero guests), not an id collision
                continue           # the random id was already taken: draw another
        raise RuntimeError("could not allocate a booking id")

    @staticmethod
    def _event(row, action, stamp):
        return {"booking_id": row["booking_id"], "version": row["version"], "action": action, "at": stamp,
                **{k: row[k] for k in SNAPSHOT_FIELDS}}

    def get_booking(self, booking_id):
        with self.engine.begin() as conn:
            row = conn.execute(select(bookings).where(bookings.c.booking_id == booking_id)).mappings().first()
        return dict(row) if row else None

    def bookings_for_phone(self, phone):
        with self.engine.begin() as conn:
            rows = conn.execute(select(bookings).where(bookings.c.phone == phone)
                                .order_by(bookings.c.date, bookings.c.time)).mappings().all()
        return [dict(r) for r in rows]

    def all_bookings(self):
        with self.engine.begin() as conn:
            rows = conn.execute(select(bookings).order_by(bookings.c.created_at)).mappings().all()
        return [dict(r) for r in rows]

    def history(self, booking_id=None):
        """Every version ever written (oldest first), for one booking or all of them."""
        query = select(booking_events).order_by(booking_events.c.id)
        if booking_id:
            query = query.where(booking_events.c.booking_id == booking_id)
        with self.engine.begin() as conn:
            return [dict(r) for r in conn.execute(query).mappings().all()]

    def update_booking(self, booking_id, updates, now, expected_version, action="modified",
                       capacity=None, dining_minutes=90, outbox=None, daily_cap=None):
        """
        Change a booking, atomically.
          * Conflict   if the booking is no longer at `expected_version`
          * NotFound   if it does not exist
          * SlotFull   if the new slot cannot take it (its own seats are not counted against it)
        Returns the new row. `capacity=None` skips the capacity check (e.g. for a cancellation).
        `outbox`: optional callable(old_row, new_row) -> [message dicts], queued in the same transaction.
        A change of date, time or status also cancels the booking's pending reminders.
        """
        stamp = _stamp(now)
        with self.engine.begin() as conn:
            row = conn.execute(select(bookings).where(bookings.c.booking_id == booking_id)
                               .with_for_update()).mappings().first()
            if row is None:
                raise NotFound(booking_id)
            if row["version"] != expected_version:
                raise Conflict(f"{booking_id} is at version {row['version']}, expected {expected_version}")
            new = dict(row)
            new.update(updates)
            if capacity is not None and new["status"] == "confirmed":
                self._lock_date(conn, new["date"])
                used = self._covers_in(conn, new["date"], new["time"], dining_minutes, exclude_id=booking_id)
                if used + new["guests"] > capacity:
                    raise SlotFull(used, capacity)
            new["version"] = row["version"] + 1
            new["updated_at"] = stamp
            changed = {k: new[k] for k in SNAPSHOT_FIELDS + ["version", "updated_at"]}
            result = conn.execute(update(bookings).where(
                bookings.c.booking_id == booking_id, bookings.c.version == expected_version).values(**changed))
            if result.rowcount != 1:
                raise Conflict(booking_id)
            conn.execute(insert(booking_events).values(**self._event(new, action, stamp)))
            if any(new[k] != row[k] for k in ("date", "time", "status")):
                self._cancel_pending(conn, booking_id, ["reminder"])
            for message in (outbox(dict(row), new) if outbox else []):
                self._enqueue(conn, message, now, daily_cap)
        return new

    def cancel_booking(self, booking_id, now, expected_version, outbox=None, daily_cap=None):
        return self.update_booking(booking_id, {"status": "cancelled"}, now, expected_version, action="cancelled",
                                   outbox=outbox, daily_cap=daily_cap)

    # ---------- the notification outbox ----------
    def _enqueue(self, conn, message, now, daily_cap=None):
        """
        Queue one message. `message`: booking_id, kind, channel, to_phone, body, dedupe_key and optionally
        variables (dict) and send_after (datetime, default now). Idempotent on dedupe_key. If the phone already
        received `daily_cap` messages in the last 24 hours the message is recorded as 'suppressed', not sent:
        a booking made with someone else's number must not become an SMS-spam tool.
        """
        import json

        if conn.execute(select(outbox.c.id).where(outbox.c.dedupe_key == message["dedupe_key"])).first():
            return
        status = "pending"
        if daily_cap is not None:
            recent = conn.execute(select(func.count()).select_from(outbox).where(
                outbox.c.to_phone == message["to_phone"],
                outbox.c.created_at >= _utc(now - timedelta(hours=24)),
                outbox.c.status.notin_(["suppressed", "cancelled"]))).scalar()
            if recent >= daily_cap:
                status = "suppressed"
        conn.execute(insert(outbox).values(
            created_at=_utc(now), send_after=_utc(message.get("send_after") or now),
            booking_id=message.get("booking_id"), kind=message["kind"], channel=message["channel"],
            to_phone=message["to_phone"], body=message["body"],
            variables=json.dumps(message["variables"]) if message.get("variables") else None,
            status=status, attempts=0, dedupe_key=message["dedupe_key"]))

    def enqueue_message(self, message, now, daily_cap=None):
        with self.engine.begin() as conn:
            self._enqueue(conn, message, now, daily_cap)

    @staticmethod
    def _cancel_pending(conn, booking_id, kinds):
        conn.execute(update(outbox).where(
            outbox.c.booking_id == booking_id, outbox.c.kind.in_(kinds), outbox.c.status == "pending"
        ).values(status="cancelled"))

    def cancel_pending(self, booking_id, kinds):
        with self.engine.begin() as conn:
            self._cancel_pending(conn, booking_id, kinds)

    def claim_due_messages(self, now, limit=20, lease_seconds=120):
        """
        Take up to `limit` due messages for sending. Each is claimed by ONE worker (a lease): two workers
        running at once never send the same message. A message whose worker died is picked up again once
        its lease expires. Returns the claimed rows (attempts already counted).
        """
        now_s = _utc(now)
        lease = _utc(now + timedelta(seconds=lease_seconds))
        query = (select(outbox)
                 .where(or_(and_(outbox.c.status == "pending", outbox.c.send_after <= now_s),
                            and_(outbox.c.status == "sending", outbox.c.locked_until <= now_s)))
                 .order_by(outbox.c.send_after, outbox.c.id).limit(limit)
                 .with_for_update(skip_locked=True))       # Postgres: skip rows another worker holds; SQLite: ignored
        with self.engine.begin() as conn:
            rows = [dict(r) for r in conn.execute(query).mappings().all()]
            for r in rows:
                r["attempts"] += 1
                conn.execute(update(outbox).where(outbox.c.id == r["id"]).values(
                    status="sending", locked_until=lease, attempts=r["attempts"]))
        return rows

    def mark_sent(self, message_id, now, provider, provider_message_id=None):
        with self.engine.begin() as conn:
            conn.execute(update(outbox).where(outbox.c.id == message_id).values(
                status="sent", sent_at=_utc(now), provider=provider, provider_message_id=provider_message_id,
                locked_until=None, last_error=None))

    def mark_retry(self, message_id, retry_at, error, provider=None):
        with self.engine.begin() as conn:
            conn.execute(update(outbox).where(outbox.c.id == message_id).values(
                status="pending", send_after=_utc(retry_at), locked_until=None, last_error=str(error)[:500],
                provider=provider))

    def mark_failed(self, message_id, error, provider=None):
        with self.engine.begin() as conn:
            conn.execute(update(outbox).where(outbox.c.id == message_id).values(
                status="failed", locked_until=None, last_error=str(error)[:500], provider=provider))

    def outbox_rows(self, status=None, booking_id=None):
        query = select(outbox).order_by(outbox.c.id)
        if status:
            query = query.where(outbox.c.status == status)
        if booking_id:
            query = query.where(outbox.c.booking_id == booking_id)
        with self.engine.begin() as conn:
            return [dict(r) for r in conn.execute(query).mappings().all()]

    # ---------- importing legacy data ----------
    def import_booking_versions(self, versions):
        """
        Import ONE booking's whole history (oldest first). Skips (returns False) if that booking_id
        already exists, so a migration can be run twice. Each version dict needs the snapshot
        fields plus booking_id, created_at, updated_at.
        """
        if not versions:
            return False
        booking_id = versions[0]["booking_id"]
        with self.engine.begin() as conn:
            if conn.execute(select(bookings.c.booking_id).where(bookings.c.booking_id == booking_id)).first():
                return False
            for number, v in enumerate(versions, start=1):
                row = {"booking_id": booking_id, "version": number, "created_at": versions[0]["created_at"],
                       "updated_at": v["updated_at"], "seating": "", "occasion": "", "diet": "", "notes": "",
                       "notify_channel": "sms", **v}
                row.update(version=number, guests=int(row["guests"]))
                action = "created" if number == 1 else ("cancelled" if row["status"] == "cancelled" else "modified")
                conn.execute(insert(booking_events).values(**self._event(row, action, v["updated_at"])))
            conn.execute(insert(bookings).values(**{k: row[k] for k in
                         ["booking_id", "version", "created_at", "updated_at"] + SNAPSHOT_FIELDS}))
        return True

    def import_feedback(self, rows):
        """Import feedback rows, skipping exact duplicates. Returns how many were new."""
        added = 0
        with self.engine.begin() as conn:
            for r in rows:
                dupe = conn.execute(select(feedback.c.id).where(
                    feedback.c.created_at == r["created_at"], feedback.c.question == r["question"],
                    feedback.c.answer == r["answer"], feedback.c.feedback == r["feedback"])).first()
                if not dupe:
                    conn.execute(insert(feedback).values(**r))
                    added += 1
        return added

    # ---------- feedback and complaints ----------
    def add_feedback(self, now, question, answer, confidence, value):
        with self.engine.begin() as conn:
            conn.execute(insert(feedback).values(
                created_at=_stamp(now), question=question, answer=answer,
                confidence=None if confidence is None else float(confidence), feedback=value))

    def feedback_rows(self):
        with self.engine.begin() as conn:
            return [dict(r) for r in conn.execute(select(feedback).order_by(feedback.c.id)).mappings().all()]

    def add_complaint(self, now, message):
        with self.engine.begin() as conn:
            conn.execute(insert(complaints).values(created_at=_stamp(now), message=message))

    def complaint_rows(self):
        with self.engine.begin() as conn:
            return [dict(r) for r in conn.execute(select(complaints).order_by(complaints.c.id)).mappings().all()]


# ============================================================
# THE PROCESS-WIDE DEFAULT STORE
# ============================================================

_stores = {}
_stores_lock = threading.Lock()


def get_store(url=None):
    """One Store per URL for the whole process (engines hold connection pools)."""
    url = normalize_url(url) if url else database_url()
    with _stores_lock:
        if url not in _stores:
            _stores[url] = Store(url)
        return _stores[url]
