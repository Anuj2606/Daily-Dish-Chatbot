"""
Table-reservation assistant for an Indian restaurant.

Pure Python (no Streamlit) so every piece can be unit-tested.

How it works: "slot filling"
----------------------------
A booking needs 5 pieces of information ("slots"):
    party_size, date, time, name, phone
The bot reads whatever the user typed, fills as many slots as it can,
validates them, and asks for the NEXT missing one. This is the same idea
used by Alexa / Google Assistant / Rasa, built with regex.

    "Book a table for 4 kal raat 8 baje"
        -> party_size=4, date=tomorrow, time=20:00   (name, phone missing)
        -> bot asks: "May I have a name for the booking?"

Conversation stages (a tiny state machine)
    idle --(booking intent)--> collecting --(all slots)--> confirming
      ^                                                        |
      +----------------- yes / cancel -------------------------+

Indian-restaurant specifics
    * Hinglish: kal, parso, aaj, "8 baje", raat / shaam / subah
    * Day-first dates: 5/12 means 5 December
    * Service windows: lunch + dinner with a closed afternoon gap
    * Bare "8" is resolved with the opening hours (-> 8 pm, not 8 am)
    * 10-digit Indian mobile numbers (6-9 start), +91 handling
    * Jain / "no onion-garlic" and pure-veg requests, kitty parties, etc.
    * Indian Standard Time (Streamlit Cloud servers run in UTC!)
"""

import csv
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

RESERVATIONS_FILE = "reservations.csv"

# All restaurant rules live here: change them, nothing else needs editing.
CONFIG = {
    "timezone": "Asia/Kolkata",
    "windows": [                      # (name, opens, closes)
        ("Lunch", time(12, 0), time(15, 30)),
        ("Dinner", time(19, 0), time(23, 0)),
    ],
    "last_seating_buffer_min": 30,    # last table = closing time - 30 min
    "slot_step_min": 30,
    "max_party": 12,
    "max_days_ahead": 60,
    "min_advance_min": 60,            # same-day bookings need 1 hour notice
    "capacity_per_slot": 40,          # guests seated at the same time
    "dining_minutes": 90,             # how long a table is occupied
    "change_cutoff_min": 120,         # cancel / modify only up to 2 hours before the booking
    "max_manage_attempts": 3,         # failed identity checks per session before we say "please call us"
}

REQUIRED_SLOTS = ["party_size", "date", "time", "name", "phone"]


def now_ist(cfg=CONFIG):
    return datetime.now(ZoneInfo(cfg["timezone"]))


# ============================================================
# STATE
# ============================================================

@dataclass
class ReservationState:
    stage: str = "idle"              # idle | collecting | confirming
    slots: dict = field(default_factory=dict)
    asked: str = None                # slot we are waiting for
    meal_hint: str = None            # "Lunch" / "Dinner" if user said so
    notes_done: bool = False         # optional special-request question

    def reset(self):
        self.stage = "idle"
        self.slots = {}
        self.asked = None
        self.meal_hint = None
        self.notes_done = False


# ============================================================
# FORMATTING
# ============================================================

def fmt_time(t):
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'}"


def fmt_date(d):
    return f"{d:%A}, {d.day} {d:%b %Y}"


def _minutes(t):
    return t.hour * 60 + t.minute


def _from_minutes(m):
    return time(m // 60, m % 60)


# ============================================================
# OPENING HOURS
# ============================================================

def is_bookable(t, cfg=CONFIG):
    m = _minutes(t)
    return any(
        _minutes(start) <= m <= _minutes(end) - cfg["last_seating_buffer_min"]
        for _, start, end in cfg["windows"]
    )


def bookable_slots(cfg=CONFIG):
    slots = []
    for _, start, end in cfg["windows"]:
        m = _minutes(start)
        last = _minutes(end) - cfg["last_seating_buffer_min"]
        while m <= last:
            slots.append(_from_minutes(m))
            m += cfg["slot_step_min"]
    return slots


def nearest_slots(t, cfg=CONFIG):
    """Closest bookable time before and after `t`."""
    slots, m = bookable_slots(cfg), _minutes(t)
    before = [s for s in slots if _minutes(s) <= m]
    after = [s for s in slots if _minutes(s) >= m]
    out = []
    if before:
        out.append(before[-1])
    if after and after[0] not in out:
        out.append(after[0])
    return out


def meal_of(t, cfg=CONFIG):
    for name, start, end in cfg["windows"]:
        if _minutes(start) <= _minutes(t) <= _minutes(end):
            return name
    return None


def window_text(cfg=CONFIG, only=None):
    parts = []
    for name, start, end in cfg["windows"]:
        if only and name != only:
            continue
        last = _from_minutes(_minutes(end) - cfg["last_seating_buffer_min"])
        parts.append(
            f"**{name}** {fmt_time(start)} – {fmt_time(end)} "
            f"(last seating {fmt_time(last)})"
        )
    return " · ".join(parts)


# ============================================================
# EXTRACTION — each function reads ONE kind of information
# ============================================================

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_NUM = r"\d{1,2}|" + "|".join(_NUMBER_WORDS)


def _to_int(token):
    return int(token) if token.isdigit() else _NUMBER_WORDS[token]


def _blank(text, match):
    """Remove a matched span so later extractors don't re-read it."""
    return text[: match.start()] + " " + text[match.end():]


# ---------- phone (Indian mobile numbers) ----------

_PHONE_OK = re.compile(r"(?<!\d)(?:\+?91[\s\-]?|0)?([6-9]\d{4}[\s\-]?\d{5})(?!\d)")
_PHONE_LOOSE = re.compile(r"(?<!\d)\+?\d[\d\s\-]{7,}\d(?!\d)")


def extract_phone(text):
    """
    Returns (normalized_phone | None, text_without_phone, looks_invalid).
    Valid = 10 digits starting with 6-9, optional +91 / 91 / 0 prefix.
    """
    m = _PHONE_OK.search(text)
    if m:
        digits = re.sub(r"\D", "", m.group(1))
        return f"+91 {digits[:5]} {digits[5:]}", _blank(text, m), False

    # Something number-like but not a valid mobile: a typo (9 digits, or a
    # landline-style number). 8 digits is skipped because "25-12-2026" is a date.
    loose = _PHONE_LOOSE.search(text)
    if loose and len(re.sub(r"\D", "", loose.group())) >= 9:
        return None, _blank(text, loose), True
    return None, text, False


# ---------- time ----------

_AMPM = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?![a-z])")
_COLON = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_BAJE = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*baje\b")
_OCLOCK = re.compile(r"\b(\d{1,2})\s*o'?clock\b")
_AT_HOUR = re.compile(
    r"(?:\bat|\baround|\bby|@)\s*(\d{1,2})(?:[:.](\d{2}))?(?!\d)"
    r"(?!\s*(?:people|persons?|guests?|pax|members?|ppl|log|of us|th\b|st\b|nd\b|rd\b))"
)


def _period(low):
    """Does the text say morning or evening? (English + Hinglish)"""
    if re.search(r"\b(?:morning|subah|savere)\b", low):
        return "am"
    if re.search(r"\b(?:afternoon|evening|night|raat|shaam|sham|dopahar)\b", low):
        return "pm"
    return None


def _resolve_hour(h, minute, low, cfg):
    """
    Turn a bare hour ("8") into a time using context.
      1. explicit period words (raat / evening / morning)
      2. otherwise the opening hours: 8 -> 20:00 because 08:00 is closed
    The confirmation step shows the final time, so a wrong guess is caught.
    """
    if h >= 13:
        return time(h, minute)
    period = _period(low)
    if period == "pm" and h == 12 and re.search(r"\b(?:raat|night)\b", low):
        return time(0, minute)  # "12 baje raat" = midnight
    if period == "am":
        return time(h % 12, minute)
    pm, am = time((h % 12) + 12, minute), time(h % 12, minute)
    if period == "pm":
        return pm
    if is_bookable(pm, cfg):
        return pm
    if is_bookable(am, cfg):
        return am
    return pm  # neither is open -> validation will explain why


def extract_time(low, expecting, cfg=CONFIG):
    """Returns (time | None, text_with_time_removed)."""
    m = re.search(r"\bnoon\b", low)
    if m:
        return time(12, 0), _blank(low, m)
    m = re.search(r"\bmidnight\b", low)
    if m:
        return time(0, 0), _blank(low, m)

    m = _AMPM.search(low)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if 1 <= h <= 12 and mi < 60:
            pm = m.group(3)[0] == "p"
            return time((h % 12) + (12 if pm else 0), mi), _blank(low, m)

    for pattern in (_COLON, _BAJE, _OCLOCK, _AT_HOUR):
        m = pattern.search(low)
        if m:
            h = int(m.group(1))
            mi = int(m.group(2) or 0) if m.lastindex and m.lastindex >= 2 else 0
            if 0 <= h <= 23 and mi < 60:
                return _resolve_hour(h, mi, low, cfg), _blank(low, m)

    if expecting == "time":
        m = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d{2}))?\s*", low)
        if m and int(m.group(1)) <= 23:
            return _resolve_hour(int(m.group(1)), int(m.group(2) or 0), low, cfg), " "
    return None, low


# ---------- date ----------

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tues": 1, "tue": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thurs": 3, "thur": 3, "thu": 3,
    "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_WEEKDAY_RE = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))

_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:of\s+)?({_MONTH_RE})\b(?:\s*,?\s*(\d{{4}}))?"
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:\s*,?\s*(\d{{4}}))?"
)
_NUMERIC_DATE = re.compile(r"\b(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{2,4}))?\b")
_WEEKDAY = re.compile(rf"\b(?:(this|next|coming|upcoming)\s+)?({_WEEKDAY_RE})\b")


def _make_date(day, month, year, today):
    """Build a date. No year given -> this year, or next year if already past."""
    try:
        if year is None:
            d = date(today.year, month, day)
            return d if d >= today else date(today.year + 1, month, day)
        year = int(year)
        return date(year + 2000 if year < 100 else year, month, day)
    except ValueError:
        return None


def extract_date(low, today, expecting):
    """Returns (date | None, text_without_date, meal_hint | None)."""
    m = re.search(r"\b(?:day after tomorrow|parso|parson|overmorrow)\b", low)
    if m:
        return today + timedelta(days=2), _blank(low, m), None
    m = re.search(r"\b(?:tomorrow|tmrw|tmr|kal)\b", low)
    if m:
        return today + timedelta(days=1), _blank(low, m), None
    m = re.search(r"\b(?:today|aaj)\b", low)
    if m:
        return today, _blank(low, m), None
    m = re.search(r"\btonight\b", low)
    if m:
        return today, _blank(low, m), "Dinner"

    m = _DAY_MONTH.search(low)
    if m:
        d = _make_date(int(m.group(1)), _MONTHS[m.group(2)], m.group(3), today)
        if d:
            return d, _blank(low, m), None
    m = _MONTH_DAY.search(low)
    if m:
        d = _make_date(int(m.group(2)), _MONTHS[m.group(1)], m.group(3), today)
        if d:
            return d, _blank(low, m), None
    m = _NUMERIC_DATE.search(low)  # day-first, the Indian way: 5/12 = 5 Dec
    if m:
        d = _make_date(int(m.group(1)), int(m.group(2)), m.group(3), today)
        if d:
            return d, _blank(low, m), None

    m = _WEEKDAY.search(low)
    if m:
        delta = (_WEEKDAYS[m.group(2)] - today.weekday()) % 7
        if m.group(1) == "next" and delta == 0:
            delta = 7  # "next friday" said on a Friday
        return today + timedelta(days=delta), _blank(low, m), None

    if expecting == "date":
        m = re.fullmatch(r"\s*(\d{1,2})(?:st|nd|rd|th)?\s*", low)
        if m and 1 <= int(m.group(1)) <= 31:  # just a day of the month
            day = int(m.group(1))
            for add in (0, 1):
                month = (today.month - 1 + add) % 12 + 1
                year = today.year + (today.month - 1 + add) // 12
                d = _make_date(day, month, year, today)
                if d and d >= today:
                    return d, " ", None
    return None, low, None


# ---------- party size ----------

def extract_party(low, expecting):
    """Returns (int | None, text_without_party)."""
    adults = re.search(rf"\b({_NUM})\s*(?:adults?|grown[- ]?ups?|elders?)\b", low)
    kids = re.search(rf"\b({_NUM})\s*(?:kids?|children|child|bachche|bachhe)\b", low)
    if adults or kids:  # "4 adults and 2 kids" -> 6 seats
        total = sum(_to_int(x.group(1)) for x in (adults, kids) if x)
        for x in (adults, kids):
            if x:
                low = _blank(low, x)
        return total, low

    m = re.search(
        rf"\b({_NUM})\s*(?:people|persons?|guests?|pax|members?|ppl|log|of us|seats?|covers?)\b",
        low,
    )
    if not m:
        m = re.search(
            rf"\b(?:party of|group of|family of|table of|table for|for|we are|we're|total)\s+({_NUM})\b",
            low,
        )
    if m:
        return _to_int(m.group(1)), _blank(low, m)

    if expecting == "party_size":
        m = re.fullmatch(rf"\s*({_NUM})\s*", low)
        if m:
            return _to_int(m.group(1)), " "
    return None, low


# ---------- name ----------

_NAME_MARKER = re.compile(
    r"(?:my name is|name is|under the name(?: of)?|in the name of|this is)\s+"
    r"([A-Za-z][A-Za-z .'\-]{1,38})",
    re.I,
)
_NAME_PREFIX = re.compile(
    r"^(?:my name is|name is|under the name(?: of)?|in the name of|this is|"
    r"i am|i'm|it's|its|myself|naam)\s+",
    re.I,
)
_NAME_STOP = re.compile(
    r"[,;\d]|\b(?:and|my|phone|number|mobile|contact|for|at|on|tomorrow|today|kal)\b",
    re.I,
)


# Replies that are answers to other questions, never a person's name
_NOT_NAMES = {
    "yes", "no", "nope", "yep", "yeah", "ok", "okay", "haan", "nahi", "nahin",
    "ji", "skip", "none", "nothing", "cancel", "confirm", "sure", "today",
    "tomorrow", "kal", "aaj", "dinner", "lunch", "please", "hello", "hi",
}


def _clean_name(candidate):
    candidate = _NAME_STOP.split(candidate)[0].strip(" .'-")
    if candidate.lower() in _NOT_NAMES:
        return None
    if 2 <= len(candidate) <= 40 and re.fullmatch(r"[A-Za-z][A-Za-z .'\-]*", candidate):
        return candidate.title()
    return None


def extract_name(text, expecting_name):
    """A name is only taken from an explicit marker, or when we just asked for it."""
    m = _NAME_MARKER.search(text)
    if m:
        return _clean_name(m.group(1))
    if expecting_name:
        return _clean_name(_NAME_PREFIX.sub("", text.strip()))
    return None


# ---------- optional details: seating, occasion, diet, meal ----------

def extract_extras(low):
    found = {}
    if re.search(r"\b(?:outdoor|outside|garden|patio|terrace|rooftop)\b", low):
        found["seating"] = "Outdoor"
    elif re.search(r"\b(?:indoor|inside|ac|a/c|air[- ]?condition\w*)\b", low):
        found["seating"] = "Indoor (AC)"
    elif re.search(r"\b(?:private|cabin)\b", low):
        found["seating"] = "Private dining"

    occasions = [
        (r"\bbirthday|\bbday|\bb'day", "Birthday"),
        (r"\banniversary", "Anniversary"),
        (r"\bkitty", "Kitty party"),
        (r"\bengagement|\bbaby shower|\bfarewell|\breunion", "Celebration"),
        (r"\bbusiness|\bcorporate|\bclient", "Business meeting"),
    ]
    for pattern, label in occasions:
        if re.search(pattern, low):
            found["occasion"] = label
            break

    if re.search(r"\bjain\b|no onion|no garlic|sattvic", low):
        found["diet"] = "Jain / no onion-garlic"
    elif re.search(r"\bpure veg", low):
        found["diet"] = "Pure vegetarian"

    if re.search(r"\blunch\b", low):
        found["meal_hint"] = "Lunch"
    elif re.search(r"\b(?:dinner|supper)\b", low):
        found["meal_hint"] = "Dinner"
    return found


# ---------- everything together ----------

def extract_slots(text, expecting, now, cfg=CONFIG):
    """
    Read one user message and return (found_slots, problems).

    `expecting` is the slot the bot just asked about. It lets a bare
    "4", "8" or "25" be understood: reply to "How many guests?" is a
    party size, reply to "What time?" is a time.
    """
    found, problems = {}, []

    phone, rest, invalid = extract_phone(text)
    if phone:
        found["phone"] = phone
    if invalid:
        problems.append("invalid_phone")
    if expecting == "phone":
        # We asked for a number and got digits that aren't one: say so.
        if not phone and not invalid and re.search(r"\d", text):
            problems.append("invalid_phone")
        return found, problems

    if expecting == "name":
        name = extract_name(rest, True)
        if name:
            found["name"] = name
        return found, problems

    low = rest.lower()
    t, low = extract_time(low, expecting, cfg)
    d, low, hint = extract_date(low, now.date(), expecting)
    n, low = extract_party(low, expecting)
    if t is not None:
        found["time"] = t
    if d is not None:
        found["date"] = d
    if n is not None:
        found["party_size"] = n
    name = extract_name(rest, False)
    if name:
        found["name"] = name

    extras = extract_extras(rest.lower())
    if hint and "meal_hint" not in extras:
        extras["meal_hint"] = hint
    found.update(extras)
    return found, problems


# ============================================================
# STORAGE + AVAILABILITY
# ============================================================

FIELDS = [
    "booking_id", "created_at", "name", "phone", "guests", "date", "time",
    "seating", "occasion", "diet", "notes", "status", "updated_at", "version",
]
# Every change (modify, cancel) appends a NEW row with the same booking_id and a higher
# version; the latest row per booking is the truth, the earlier rows are the audit trail.


def reservations_path():
    """Where bookings live. DAILY_DISH_RESERVATIONS overrides the default (used by tests)."""
    return os.environ.get("DAILY_DISH_RESERVATIONS", RESERVATIONS_FILE)


def ensure_schema(path):
    """Upgrade a file written before `updated_at` / `version` existed (header rewrite, rows kept)."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == FIELDS:
            return
        rows = list(reader)
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row.setdefault("version", "1")
            row["version"] = row.get("version") or "1"
            row["updated_at"] = row.get("updated_at") or row.get("created_at", "")
            writer.writerow(row)
    os.replace(tmp, path)


def _read_rows(path):
    """Every row ever written (all versions), old files included."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["version"] = row.get("version") or "1"
        row["updated_at"] = row.get("updated_at") or row.get("created_at", "")
    return rows


def latest_rows(path):
    """booking_id -> its newest row (what the booking looks like NOW)."""
    latest = {}
    for row in _read_rows(path):
        latest[row["booking_id"]] = row   # file order = time order
    return latest


def booked_covers(path, day, t, cfg=CONFIG, exclude_id=None):
    """
    Guests already seated within the dining window around time `t`, counting only the
    CURRENT version of confirmed bookings. `exclude_id`: leave one booking out (when that
    booking is itself being moved, its own seats must not block the move).
    """
    total = 0
    for row in latest_rows(path).values():
        if row["status"] != "confirmed" or row["date"] != day.isoformat() or row["booking_id"] == exclude_id:
            continue
        other = time.fromisoformat(row["time"])
        if abs(_minutes(other) - _minutes(t)) < cfg["dining_minutes"]:
            total += int(row["guests"])
    return total


def _append_row(path, row):
    ensure_schema(path)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def save_reservation(slots, now, path=None):
    path = path or reservations_path()
    booking_id = "DD-" + uuid.uuid4().hex[:6].upper()
    stamp = now.isoformat(timespec="seconds")
    _append_row(path, {
        "booking_id": booking_id,
        "created_at": stamp,
        "name": slots["name"],
        "phone": slots["phone"],
        "guests": slots["party_size"],
        "date": slots["date"].isoformat(),
        "time": slots["time"].strftime("%H:%M"),
        "seating": slots.get("seating", ""),
        "occasion": slots.get("occasion", ""),
        "diet": slots.get("diet", ""),
        "notes": slots.get("notes", ""),
        "status": "confirmed",
        "updated_at": stamp,
        "version": 1,
    })
    return booking_id


def append_version(path, booking_id, updates, now):
    """Write a new version of an existing booking (a change or a cancellation). Returns the new row."""
    current = latest_rows(path)[booking_id]
    new = dict(current)
    new.update({k: str(v) for k, v in updates.items()})
    new["version"] = str(int(current["version"]) + 1)
    new["updated_at"] = now.isoformat(timespec="seconds")
    _append_row(path, new)
    return new


# ============================================================
# VALIDATION — business rules
# ============================================================

def validate(state, now, path, cfg=CONFIG, exclude_id=None):
    """Drop any slot that breaks a rule; return messages explaining why."""
    s, msgs = state.slots, []
    today = now.date()

    n = s.get("party_size")
    if n is not None and not 1 <= n <= cfg["max_party"]:
        msgs.append(
            f"I can book tables for 1 to {cfg['max_party']} guests here. "
            "For larger groups, please call our events coordinator. 🙏"
        )
        del s["party_size"]

    d = s.get("date")
    if d is not None and d < today:
        msgs.append(f"{fmt_date(d)} has already passed. Please pick a date from today onwards.")
        del s["date"]
    elif d is not None and d > today + timedelta(days=cfg["max_days_ahead"]):
        msgs.append(f"We take bookings up to {cfg['max_days_ahead']} days in advance. Please choose an earlier date.")
        del s["date"]

    t = s.get("time")
    if t is not None and not is_bookable(t, cfg):
        near = " or ".join(f"**{fmt_time(x)}**" for x in nearest_slots(t, cfg))
        msgs.append(
            f"Sorry, we can't seat guests at {fmt_time(t)}. {window_text(cfg)}.\n\n"
            f"Nearest available times: {near}."
        )
        del s["time"]

    d, t = s.get("date"), s.get("time")
    if d is not None and t is not None:
        when = datetime.combine(d, t, tzinfo=now.tzinfo)
        if when < now + timedelta(minutes=cfg["min_advance_min"]):
            msgs.append(
                f"For same-day bookings we need at least {cfg['min_advance_min']} minutes' notice. "
                "Please choose a later time or another day."
            )
            del s["time"]

    d, t, n = s.get("date"), s.get("time"), s.get("party_size")
    if d is not None and t is not None and n is not None:
        if booked_covers(path, d, t, cfg, exclude_id) + n > cfg["capacity_per_slot"]:
            msgs.append(
                f"We're fully booked around {fmt_time(t)} on {fmt_date(d)}. "
                "Would you like a different time or date?"
            )
            del s["time"]
    return msgs


# ============================================================
# CONVERSATION
# ============================================================

_CANCEL = re.compile(
    r"\b(?:cancel|stop|never ?mind|abort|exit|quit|forget it|rehne do|chhod do)\b"
)
_YES = re.compile(
    r"(?:y|yes|yeah|yep|yup|ya|haan|haa|han|ha|ji|ji haan|ok|okay|sure|confirm|"
    r"confirmed|correct|right|done|theek hai|thik hai|sahi hai|kar do|book it|go ahead)"
    r"(?:\s+(?:please|pls|ji|confirm))?"
)
_NO = re.compile(r"(?:no|nope|nahi|nahin|na)")
_SKIP = re.compile(
    r"(?:no|nope|nothing|none|nahi|nahin|skip|nil|n/?a|no thanks|nothing special|"
    r"no special requests?|that's all|thats all|all good)"
)


def is_reservation_query(text):
    """Does this message START a booking? (also Hinglish: 'table book karna hai')"""
    return bool(
        re.search(
            r"\b(?:book|reserve)\b"
            r"|\btable\s+for\b"
            r"|\b(?:need|want|get|like)\s+(?:a\s+)?table\b"
            r"|\b(?:make|want|would like|wish)(?:\s+to\s+make)?\s+(?:a\s+)?reservation\b"
            r"|\btable\s+(?:chahiye|chahie|book)\b",
            text.lower(),
        )
    )


def question(slot, state, cfg=CONFIG):
    if slot == "party_size":
        return (f"How many guests will be dining? (up to {cfg['max_party']}; "
                "kids count too 👨‍👩‍👧‍👦)")
    if slot == "date":
        return "Which date? You can say *today*, *kal*, *Saturday* or *25 Dec*."
    if slot == "time":
        if state.meal_hint:
            return (f"What time for {state.meal_hint.lower()}? "
                    f"{window_text(cfg, only=state.meal_hint)}.")
        return f"What time would you like? {window_text(cfg)}."
    if slot == "name":
        return "May I have a name for the booking?"
    if slot == "phone":
        return "Please share your 10-digit mobile number so we can reach you if needed."
    return ("Any special request? e.g. birthday / anniversary, Jain or no "
            "onion-garlic food, high chair, wheelchair access, outdoor seating. "
            "Say *no* to skip.")


def summary(state):
    s = state.slots
    lines = [
        "📋 **Please confirm your booking**",
        f"- 👥 Guests: **{s['party_size']}**",
        f"- 📅 Date: **{fmt_date(s['date'])}**",
        f"- 🕗 Time: **{fmt_time(s['time'])}** ({meal_of(s['time']) or 'Table'})",
        f"- 🙋 Name: **{s['name']}**",
        f"- 📱 Mobile: **{s['phone']}**",
    ]
    for key, label, icon in (("seating", "Seating", "🪑"), ("occasion", "Occasion", "🎉"),
                             ("diet", "Food", "🥗"), ("notes", "Note", "📝")):
        if s.get(key):
            lines.append(f"- {icon} {label}: {s[key]}")
    lines.append(
        '\nReply **yes** to confirm, or tell me what to change '
        '(e.g. *"make it 5 people"*, *"9 pm"*, *"Sunday"*).'
    )
    return "\n".join(lines)


def current_prompt(state):
    """Reminder text used when the user detours to another question."""
    if state.stage == "confirming":
        return "Reply **yes** to confirm your booking, or tell me what to change."
    return question(state.asked or "party_size", state)


def _advance(state, found, problems, now, path, cfg):
    """Store what we learnt, validate, and decide what to say next."""
    msgs = []
    for key, value in found.items():
        if key == "meal_hint":
            state.meal_hint = value
        else:
            state.slots[key] = value

    if "invalid_phone" in problems:
        msgs.append("That doesn't look like a valid Indian mobile number. "
                    "I need 10 digits starting with 6–9 (a +91 prefix is fine).")

    msgs += validate(state, now, path, cfg)

    missing = next((k for k in REQUIRED_SLOTS if k not in state.slots), None)
    if missing:
        state.stage, state.asked = "collecting", missing
        msgs.append(question(missing, state, cfg))
    elif not state.notes_done:
        state.stage, state.asked = "collecting", "notes"
        msgs.append(question("notes", state, cfg))
    else:
        state.stage, state.asked = "confirming", None
        msgs.append(summary(state))
    return "\n\n".join(msgs)


def handle_message(state, text, now=None, path=None,
                   defer_check=None, cfg=CONFIG):
    """
    Process one user message and return the bot's reply.

    Returns None when the message is clearly NOT about the booking
    (e.g. "do you have parking?") so the caller can answer it normally
    and then remind the user about the pending booking.
    """
    now = now or now_ist(cfg)
    path = path or reservations_path()
    low = text.lower().strip(" .!?")
    other_question = defer_check or (lambda t: "?" in t)

    if state.stage == "idle":
        state.reset()
        state.stage = "collecting"
        found, problems = extract_slots(text, None, now, cfg)
        intro = "Namaste! 🙏 I'd be happy to book a table for you."
        return intro + "\n\n" + _advance(state, found, problems, now, path, cfg)

    if _CANCEL.search(low):
        state.reset()
        return "No problem, I've cancelled the booking request. Let me know if you need anything else! 🙏"

    if state.stage == "confirming":
        if _YES.fullmatch(low):
            booking_id = save_reservation(state.slots, now, path)
            s = state.slots
            state.reset()
            return (
                f"✅ **Booking confirmed!** Your booking ID is **{booking_id}**.\n\n"
                f"{s['party_size']} guests · {fmt_date(s['date'])} · {fmt_time(s['time'])}\n\n"
                "We'll hold your table for 15 minutes after the booking time. "
                "Dhanyavaad, we look forward to welcoming you! 🙏"
            )
        if _NO.fullmatch(low):
            return "Sure, what would you like to change? (or say *cancel*)"
        found, problems = extract_slots(text, None, now, cfg)
        if not found and not problems:
            if other_question(text):
                return None
            return "Please reply **yes** to confirm, or tell me what to change."
        return _advance(state, found, problems, now, path, cfg)

    # stage == "collecting"
    if state.asked == "notes":
        if _SKIP.fullmatch(low):
            found = {}
        elif "?" in text:  # a statement like "jain food please" IS the note
            return None
        else:
            found = extract_extras(text.lower())
            found.pop("meal_hint", None)
            state.slots["notes"] = text.strip()
        state.notes_done = True
        return _advance(state, found, [], now, path, cfg)

    found, problems = extract_slots(text, state.asked, now, cfg)
    if not found and not problems:
        if other_question(text):
            return None
        return "Sorry, I didn't catch that. " + question(state.asked, state, cfg)
    return _advance(state, found, problems, now, path, cfg)
