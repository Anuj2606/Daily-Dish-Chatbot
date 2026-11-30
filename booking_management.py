"""
Cancel or change an existing table booking.

Pure Python (no Streamlit), same style as reservation.py, so every rule can be unit-tested.

Conversation (a second small state machine next to the new-booking one)

    idle --"cancel my booking" / "change my booking"--> identify
    identify --(phone + booking ID or name match)--> confirm_cancel | modify_collect | pick
    pick     --(which of your bookings?)-----------> confirm_cancel | modify_collect
    confirm_cancel  --yes--> booking cancelled        --no--> kept
    modify_collect  --(new date / time / guests, validated)--> modify_confirm --yes--> booking updated

Identity: there is no SMS/WhatsApp OTP yet, so a booking can only be touched with the registered
MOBILE NUMBER plus either the BOOKING ID or the NAME on it. After `max_manage_attempts` failed
attempts in one session the bot stops and asks the guest to phone the restaurant. This is
a speed bump, not real authentication: anyone who knows a guest's number and name could act on
their booking. A one-time code over SMS/WhatsApp is the proper fix (see README, "Remaining work").

Rules (all in reservation.CONFIG): changes are allowed until `change_cutoff_min` before the
booking; a changed slot must pass the same hours / notice / capacity rules as a new booking, and
the capacity check does NOT count the booking's own seats. Every change bumps the booking's version and
writes a history row (storage.Store); a change made from a stale copy is rejected, never merged blindly.
"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time

import notifications
from canned_replies import RESTAURANT_PHONE
from reservation import (
    _NO,
    _YES,
    CONFIG,
    ReservationState,
    extract_name,
    extract_phone,
    extract_slots,
    fmt_date,
    fmt_time,
    now_ist,
    validate,
)
from storage import Conflict, NotFound, SlotFull, get_store

# ============================================================
# DETECTION
# ============================================================

BOOKING_ID = re.compile(r"\bDD-?([0-9A-F]{6})\b", re.IGNORECASE)

_CANCEL_VERB = r"(?:cancel(?:l?ed|ling)?|radd)"
_MODIFY_VERB = (r"(?:change|changing|modify|reschedule|re-?schedule|postpone|prepone|update|edit|shift|move|"
                r"badal(?:na|o|ni|ne)?|badlo)")
_STRONG_MODIFY = r"(?:reschedule|re-?schedule|postpone|prepone)"
_NOUN = r"(?:booking|reservation|table|reserved|seats?)"
_POLICY = re.compile(
    r"cancell?ation\s+(?:policy|charges?|fees?|rules?)"
    r"|(?:policy|charges?|fees?)\s+(?:for|on|of)\s+cancell?(?:ation|ing)"
    r"|refund\s+policy|do you charge.*cancel|no[- ]?show"
)


def _has_noun_or_id(low):
    return bool(re.search(rf"\b{_NOUN}\b", low) or BOOKING_ID.search(low))


def is_cancel_request(text):
    low = text.lower()
    return bool(re.search(rf"\b{_CANCEL_VERB}\b", low) and _has_noun_or_id(low))


def is_modify_request(text):
    low = text.lower()
    return bool(re.search(rf"\b{_STRONG_MODIFY}\b", low)
                or (re.search(rf"\b{_MODIFY_VERB}\b", low) and _has_noun_or_id(low)))


def is_policy_question(text):
    return bool(_POLICY.search(text.lower()))


def is_manage_query(text):
    """Does this message START cancelling / changing a booking (or ask about the policy)?"""
    return is_cancel_request(text) or is_modify_request(text) or is_policy_question(text)


# ============================================================
# STATE
# ============================================================

@dataclass
class ManageState:
    stage: str = "idle"       # idle | identify | pick | confirm_cancel | modify_collect | modify_confirm
    action: str = None        # cancel | modify
    phone: str = None
    ref: tuple = None         # ("id", "DD-1A2B3C") or ("name", "anuj sawant")
    matches: list = field(default_factory=list)   # candidate booking rows when there are several
    booking: dict = None
    changes: dict = field(default_factory=dict)   # {"party_size": 6, "date": date, "time": time}
    attempts: int = 0         # failed identity checks this session
    locked: bool = False

    def reset(self):
        """End the current task. The lockout survives: it protects the whole session."""
        self.stage, self.action, self.phone, self.ref = "idle", None, None, None
        self.matches, self.booking, self.changes = [], None, {}


# ============================================================
# HELPERS
# ============================================================

_EXIT = re.compile(r"\b(?:stop|never ?mind|abort|exit|quit|forget it|rehne do|chhod do|leave it)\b")


def _is_yes(low):
    return bool(_YES.fullmatch(low) or re.match(r"(?:yes|yeah|yep|yup|haan|ha|han|ji|ok|okay|sure|confirm|kar\s*do)\b", low))


def _is_no(low):
    return bool(_NO.fullmatch(low) or re.match(r"(?:no|nope|nahi|nahin|na|dont|don't|keep)\b", low))


def mask_phone(phone):
    return f"+91 XXXXX {phone[-5:]}" if phone else ""


def _slots(row):
    return {"party_size": int(row["guests"]), "date": date.fromisoformat(row["date"]),
            "time": time.fromisoformat(row["time"])}


def _start(row, now):
    s = _slots(row)
    return datetime.combine(s["date"], s["time"], tzinfo=now.tzinfo)


def _minutes_until(row, now):
    return (_start(row, now) - now).total_seconds() / 60


def _name_matches(ref_name, stored):
    a, b = set(ref_name.casefold().split()), set(stored.casefold().split())
    return bool(a) and a <= b


def _ref_matches(ref, row):
    kind, value = ref
    if kind == "id":
        return row["booking_id"].upper() == value
    return _name_matches(value, row["name"])


def booking_line(row):
    s = _slots(row)
    return (f"{s['party_size']} guests · {fmt_date(s['date'])} · {fmt_time(s['time'])} · "
            f"ID **{row['booking_id']}** · {row['name']}")


def _hours_text(cfg):
    hours = cfg["change_cutoff_min"] / 60
    return f"{hours:g} hour" + ("" if hours == 1 else "s")


def cancellation_policy_reply(cfg=CONFIG):
    return (
        f"You can cancel or change a table booking right here in this chat, up to {_hours_text(cfg)} before the "
        "booking time. I'll need the mobile number it was booked with, plus the booking ID or the name on it.\n\n"
        f"Inside that window, or for anything about charges, please call us on **{RESTAURANT_PHONE}**. 🙏\n\n"
        "To start, just say *cancel my booking* or *change my booking*."
    )


def _too_late_reply(row, now, cfg):
    return (f"Sorry, bookings can only be changed or cancelled up to {_hours_text(cfg)} before the booking time, and "
            f"this one ({fmt_date(_slots(row)['date'])}, {fmt_time(_slots(row)['time'])}) is closer than that. "
            f"Please call us on **{RESTAURANT_PHONE}** and we'll help. 🙏")


def _locked_reply():
    return ("For security I can't look up more bookings in this chat. "
            f"Please call us on **{RESTAURANT_PHONE}** and we'll help you. 🙏")


def current_prompt(state):
    """Reminder text for when the guest detours to another question mid-way."""
    if state.stage == "identify":
        return _ask_identity(state)
    if state.stage == "pick":
        return "Which booking do you mean? Reply with its number or booking ID."
    if state.stage == "confirm_cancel":
        return "Reply **yes** to cancel this booking, or **no** to keep it."
    if state.stage == "modify_collect":
        return _ask_changes()
    if state.stage == "modify_confirm":
        return "Reply **yes** to save these changes, or tell me what else to change."
    return ""


def _ask_identity(state):
    verb = "cancel" if state.action == "cancel" else "change"
    if not state.phone and not state.ref:
        return (f"Sure, I can help you {verb} a booking. Please share the mobile number it was booked with, "
                "and the booking ID (like DD-1A2B3C) or the name on the booking.")
    if not state.phone:
        return "Please share the 10-digit mobile number the booking was made with."
    return "And the booking ID (like DD-1A2B3C), or the name the booking is under?"


def _ask_changes():
    return ('What would you like to change? You can say the new date, time or number of guests, '
            'for example *"make it 6 people"*, *"move to Sunday 9 pm"*. Say *no* to leave it as it is.')


# ============================================================
# THE CONVERSATION
# ============================================================

def _read_identity(state, text):
    """Take a phone number and a booking ID / name out of one message. Returns problems."""
    problems = []
    # The booking ID is taken out FIRST: an ID ending in "91" followed by a phone number ("DD-698D91 98765 43210")
    # would otherwise be read as a +91 country code and the phone extractor would swallow the end of the ID.
    m = BOOKING_ID.search(text)
    if m:
        state.ref = ("id", "DD-" + m.group(1).upper())
        text = text[: m.start()] + " " + text[m.end():]
    phone, rest, invalid = extract_phone(text)
    if phone:
        state.phone = phone
    if invalid:
        problems.append("invalid_phone")
    if not m and state.ref is None:
        # a bare reply is only taken as a NAME once we have the phone and are asking for it
        name = extract_name(rest, expecting_name=state.phone is not None and phone is None)
        if name:
            state.ref = ("name", name.casefold())
    return problems


def _lookup(state, now, store, cfg):
    mine = [r for r in store.bookings_for_phone(state.phone) if _ref_matches(state.ref, r)]
    if not mine:
        state.attempts += 1
        if state.attempts >= cfg["max_manage_attempts"]:
            state.locked = True
            state.reset()
            return _locked_reply()
        state.phone, state.ref = None, None
        left = cfg["max_manage_attempts"] - state.attempts
        return ("I couldn't find a confirmed booking matching those details. Please check the mobile number and "
                f"the booking ID or name, and send them again ({left} {'try' if left == 1 else 'tries'} left).\n\n"
                + _ask_identity(state))

    upcoming = [r for r in mine if r["status"] == "confirmed" and _start(r, now) >= now]
    if not upcoming:
        if any(r["status"] == "cancelled" for r in mine):
            reply = "That booking has already been cancelled. If you'd like a table, just say *book a table*. 🙏"
        else:
            reply = "That booking is already over, so there is nothing to change. Say *book a table* for a new one. 🙏"
        state.reset()
        return reply

    if len(upcoming) == 1:
        return _use_booking(state, upcoming[0], now, cfg)

    state.stage, state.matches = "pick", sorted(upcoming, key=lambda r: _start(r, now))
    lines = [f"{i}. {booking_line(r)}" for i, r in enumerate(state.matches, start=1)]
    return "I found more than one upcoming booking:\n\n" + "\n".join(lines) + "\n\nWhich one do you mean? Reply with its number."


def _use_booking(state, row, now, cfg):
    if _minutes_until(row, now) < cfg["change_cutoff_min"]:
        reply = _too_late_reply(row, now, cfg)
        state.reset()
        return reply
    state.booking, state.matches = row, []
    if state.action == "cancel":
        state.stage = "confirm_cancel"
        return f"I found this booking:\n\n- {booking_line(row)}\n\nShall I **cancel** it? Reply **yes** to cancel, or **no** to keep it."
    state.stage = "modify_collect"
    return f"I found this booking:\n\n- {booking_line(row)}\n\n" + _ask_changes()


def _preview(state, now, store, cfg):
    """Validate the requested changes against the same rules as a new booking. -> (messages, valid_changes)"""
    tmp = ReservationState()
    tmp.slots = {**_slots(state.booking), **state.changes}
    msgs = validate(tmp, now, store, cfg, exclude_id=state.booking["booking_id"])
    valid = {k: v for k, v in state.changes.items() if k in tmp.slots and tmp.slots[k] == v}
    current = _slots(state.booking)
    return msgs, {k: v for k, v in valid.items() if v != current[k]}


def _change_summary(row, changes):
    cur = _slots(row)
    parts = []
    if "party_size" in changes:
        parts.append(f"- 👥 Guests: {cur['party_size']} → **{changes['party_size']}**")
    if "date" in changes:
        parts.append(f"- 📅 Date: {fmt_date(cur['date'])} → **{fmt_date(changes['date'])}**")
    if "time" in changes:
        parts.append(f"- 🕗 Time: {fmt_time(cur['time'])} → **{fmt_time(changes['time'])}**")
    return "\n".join(parts)


def handle_manage_message(state, text, now=None, store=None, defer_check=None, cfg=CONFIG):
    """
    Process one message of a cancel / change conversation and return the reply.
    Returns None when the message is clearly about something else (so the caller can answer it
    normally and remind the guest that their request is still open).
    """
    now = now or now_ist(cfg)
    store = store or get_store()
    low = text.lower().strip(" .!?")
    other_question = defer_check or (lambda t: "?" in t)

    # ---------- start ----------
    if state.stage == "idle":
        if is_policy_question(text) and not (is_cancel_request(text) or is_modify_request(text)):
            return cancellation_policy_reply(cfg)
        if state.locked:
            return _locked_reply()
        state.action = "cancel" if is_cancel_request(text) else "modify"
        state.stage = "identify"
        problems = _read_identity(state, text)
        return _advance_identify(state, problems, now, store, cfg)

    if _EXIT.search(low):
        state.reset()
        return "Okay, I've left your booking as it is. Anything else I can help with? 🙏"

    # ---------- identify ----------
    if state.stage == "identify":
        before = (state.phone, state.ref)
        problems = _read_identity(state, text)
        if (state.phone, state.ref) == before and not problems:
            if other_question(text):
                return None
            return "Sorry, I didn't catch that. " + _ask_identity(state)
        return _advance_identify(state, problems, now, store, cfg)

    # ---------- pick one of several ----------
    if state.stage == "pick":
        chosen = None
        m = re.fullmatch(r"\s*(?:no\.?\s*)?(\d{1,2})\s*", low)
        if m and 1 <= int(m.group(1)) <= len(state.matches):
            chosen = state.matches[int(m.group(1)) - 1]
        else:
            ident = BOOKING_ID.search(text)
            if ident:
                chosen = next((r for r in state.matches if r["booking_id"] == "DD-" + ident.group(1).upper()), None)
        if chosen is None:
            if other_question(text):
                return None
            return "Please reply with the number of the booking (for example 1), or its booking ID."
        return _use_booking(state, chosen, now, cfg)

    # ---------- cancel: confirm ----------
    if state.stage == "confirm_cancel":
        if _is_yes(low):
            return _do_cancel(state, now, store, cfg)
        if _is_no(low):
            state.reset()
            return "Okay, your booking is **kept** as it was. 🙏"
        if other_question(text):
            return None
        return "Please reply **yes** to cancel this booking, or **no** to keep it."

    # ---------- modify: collect changes ----------
    if state.stage in ("modify_collect", "modify_confirm"):
        if state.stage == "modify_confirm" and _is_yes(low):
            return _do_modify(state, now, store, cfg)
        if _is_no(low):
            state.reset()
            return "Okay, nothing was changed. 🙏"
        found, _ = extract_slots(text, None, now, cfg)
        new = {k: found[k] for k in ("party_size", "date", "time") if k in found}
        if not new:
            if other_question(text):
                return None
            return "Sorry, I didn't catch that. " + (
                _ask_changes() if state.stage == "modify_collect" else current_prompt(state))
        state.changes.update(new)
        msgs, valid = _preview(state, now, store, cfg)
        state.changes = valid
        if not valid:
            state.stage = "modify_collect"
            return "\n\n".join(msgs + [_ask_changes()]) if msgs else (
                "That's what your booking already says. " + _ask_changes())
        state.stage = "modify_confirm"
        body = "Here is the change:\n\n" + _change_summary(state.booking, valid)
        if msgs:
            body = "\n\n".join(msgs) + "\n\n" + body
        return body + "\n\nReply **yes** to save it, or tell me what else to change."

    return None


def _advance_identify(state, problems, now, store, cfg):
    msgs = []
    if "invalid_phone" in problems:
        msgs.append("That doesn't look like a valid Indian mobile number: I need 10 digits starting with 6–9.")
    if state.phone and state.ref:
        reply = _lookup(state, now, store, cfg)
        return "\n\n".join(msgs + [reply]) if msgs else reply
    msgs.append(_ask_identity(state))
    return "\n\n".join(msgs)


def _fresh(state, store):
    """The booking as it is NOW (someone may have changed it since we looked)."""
    return store.get_booking(state.booking["booking_id"])


_CHANGED_ELSEWHERE = ("That booking was just changed from somewhere else, so to be safe I haven't touched it. "
                      "Please say *cancel my booking* or *change my booking* to start again. 🙏")


def _do_cancel(state, now, store, cfg):
    row = _fresh(state, store)
    if row is None or row["status"] != "confirmed":
        state.reset()
        return "That booking has already been cancelled, so there is nothing more to do. 🙏"
    if _minutes_until(row, now) < cfg["change_cutoff_min"]:
        reply = _too_late_reply(row, now, cfg)
        state.reset()
        return reply
    try:
        cancelled = store.cancel_booking(
            row["booking_id"], now, row["version"],
            outbox=notifications.on_changed(now) if notifications.get_provider() else None,
            daily_cap=notifications.NOTIFY["daily_cap_per_phone"])
    except (Conflict, NotFound):
        state.reset()
        return _CHANGED_ELSEWHERE
    line = booking_line(row)
    state.reset()
    state.attempts = 0
    sent = notifications.guest_line(cancelled, notifications.get_provider())
    return (f"✅ **Booking cancelled.**\n\n- {line}\n\n" + (sent + "\n\n" if sent else "")
            + "We hope to see you another time. Dhanyavaad! 🙏")


def _do_modify(state, now, store, cfg):
    row = _fresh(state, store)
    if row is None or row["status"] != "confirmed":
        state.reset()
        return "That booking is no longer active, so I can't change it. Say *book a table* for a new one. 🙏"
    if _minutes_until(row, now) < cfg["change_cutoff_min"]:
        reply = _too_late_reply(row, now, cfg)
        state.reset()
        return reply
    state.booking = row
    msgs, valid = _preview(state, now, store, cfg)   # re-check: the slot may have filled up meanwhile
    if msgs or not valid:
        state.changes = valid
        state.stage = "modify_collect"
        return "\n\n".join(msgs + [_ask_changes()]) if msgs else _ask_changes()
    updates = {
        **({"guests": valid["party_size"]} if "party_size" in valid else {}),
        **({"date": valid["date"].isoformat()} if "date" in valid else {}),
        **({"time": valid["time"].strftime("%H:%M")} if "time" in valid else {}),
    }
    try:
        # the database re-checks capacity inside the same transaction as the write
        new_row = store.update_booking(row["booking_id"], updates, now, row["version"], action="modified",
                                       capacity=cfg["capacity_per_slot"], dining_minutes=cfg["dining_minutes"],
                                       outbox=notifications.on_changed(now) if notifications.get_provider() else None,
                                       daily_cap=notifications.NOTIFY["daily_cap_per_phone"])
    except SlotFull:
        state.changes = {}
        state.stage = "modify_collect"
        return ("Sorry, that slot has just filled up while we were talking. Please choose another time or date. "
                + _ask_changes())
    except (Conflict, NotFound):
        state.reset()
        return _CHANGED_ELSEWHERE
    line = booking_line(new_row)
    state.reset()
    state.attempts = 0
    sent = notifications.guest_line(new_row, notifications.get_provider())
    return f"✅ **Booking updated.**\n\n- {line}\n\n" + (sent + "\n\n" if sent else "") + "See you then! Dhanyavaad! 🙏"
