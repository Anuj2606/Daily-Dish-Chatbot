"""
SMS / WhatsApp notifications for bookings: confirmation, change, cancellation and a reminder.

How a message travels
---------------------
1. A booking is created / changed / cancelled. In the SAME database transaction, the messages to send
   are written to the `outbox` table (storage.Store). A crash cannot lose them, and a booking that is
   rolled back never sends anything.
2. `dispatch_pending` takes due messages from the outbox, hands them to a PROVIDER, and records the
   result. Temporary failures are retried with a growing delay; permanent ones (invalid number) are
   not. Two workers never send the same message (each message is leased to one worker).
3. Reminders are messages with a future `send_after`; changing or cancelling the booking cancels them.

Providers (chosen by environment variables, see `get_provider`)
    NOTIFY_PROVIDER unset      notifications are OFF: nothing is queued
    NOTIFY_PROVIDER=log        development: messages are logged (phone numbers masked), nothing is sent
    NOTIFY_PROVIDER=twilio     Twilio SMS and WhatsApp (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and
                               TWILIO_SMS_FROM or TWILIO_MESSAGING_SERVICE_SID, TWILIO_WHATSAPP_FROM)
Adding another provider (MSG91, Gupshup, ...) means writing one class with a `send(message)` method.

What this module does NOT solve (read before going live)
    * India: transactional SMS must use sender IDs and message templates registered under TRAI's DLT
      rules. The SMS texts below are fixed templates with placeholders so they CAN be registered;
      the registration itself is done with your SMS provider.
    * WhatsApp: a business may message a customer outside a 24-hour window only with a template approved
      by Meta. Set TWILIO_WA_TEMPLATE_<KIND> content SIDs (e.g. TWILIO_WA_TEMPLATE_CONFIRMATION) for that;
      without them plain text is sent, which works in the Twilio sandbox / inside the 24-hour window.
    * Abuse: anyone can type any phone number into a booking. A per-number daily cap limits the damage;
      proper protection is a one-time code before a number is trusted (not built yet).
"""

import base64
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta

from canned_replies import RESTAURANT_PHONE as _VERIFIED_PHONE

logger = logging.getLogger(__name__)

NOTIFY = {
    "brand": "Daily Dish",                 # short name: SMS length (and cost) matters
    "phone": _VERIFIED_PHONE or "the restaurant",   # read as "call {phone}": a number only if one is configured
    "reminder_hours_before": 3,
    "daily_cap_per_phone": 6,              # messages per number per 24 hours; more are 'suppressed'
    "max_attempts": 5,
    "retry_minutes": [2, 10, 30, 120],     # delay before attempt 2, 3, 4, 5
    "lease_seconds": 120,
}

# ============================================================
# TEXTS
# ============================================================
# SMS texts are plain ASCII on purpose: one emoji or accented letter switches the whole message to a
# 70-character-per-segment encoding and roughly doubles the cost. Placeholders in braces.

SMS = {
    "confirmation": "{brand}: Table for {guests} confirmed {when}. ID {id}. To change or cancel, chat with us or call {phone}.",
    "modified": "{brand}: Booking {id} updated: {guests} guests, {when}. Questions? Call {phone}.",
    "cancelled": "{brand}: Booking {id} for {when} is cancelled. Hope to see you soon!",
    "reminder": "{brand} reminder: table for {guests} {when}. ID {id}. To change, call {phone}. See you soon!",
}

WHATSAPP = {
    "confirmation": ("✅ *{brand}*: your table for {guests} is confirmed for {when}.\nBooking ID: *{id}*\n"
                     "To change or cancel, message us here or call {phone}. Dhanyavaad! 🙏"),
    "modified": "✏️ *{brand}*: booking *{id}* is updated: {guests} guests, {when}.\nQuestions? Call {phone}. 🙏",
    "cancelled": "❌ *{brand}*: booking *{id}* for {when} is cancelled.\nHope to see you soon! 🙏",
    "reminder": ("⏰ *{brand}* reminder: your table for {guests} is {when}.\nBooking ID: *{id}*\n"
                 "Need to change it? Call {phone}. See you soon! 🙏"),
}

# the order of values handed to a provider-side template ({{1}}, {{2}}, ...)
TEMPLATE_ORDER = ["brand", "guests", "when", "id", "phone"]

SMS_KINDS = tuple(SMS)


def _fmt_time(t):
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'}"


def when_text(day, t, now=None):
    """'Sat 28 Nov, 8:00 pm'; relative ('today at 8:00 pm', 'tomorrow ...') when `now` is given."""
    clock = _fmt_time(t)
    if now is not None:
        delta = (day - now.date()).days
        if delta == 0:
            return f"today at {clock}"
        if delta == 1:
            return f"tomorrow at {clock}"
    return f"{day:%a} {day.day} {day:%b}, {clock}"


GSM7_BASIC = set("@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà")


def sms_segments(text):
    """How many SMS parts (and so how many charges) a text costs: 160 GSM characters or 70 otherwise per part."""
    if all(ch in GSM7_BASIC for ch in text):
        return 1 if len(text) <= 160 else -(-len(text) // 153)
    return 1 if len(text) <= 70 else -(-len(text) // 67)


def to_e164(phone):
    """'+91 98765 43210' -> '+919876543210'. Raises ValueError for anything that is not an Indian mobile number."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not re.fullmatch(r"[6-9]\d{9}", digits):
        raise ValueError(f"not an Indian mobile number: {phone!r}")
    return "+91" + digits


def mask(phone):
    return phone[:3] + "XXXXX" + phone[-5:] if phone and len(phone) >= 8 else "XXXX"


def channel_label(channel):
    return {"sms": "SMS", "whatsapp": "WhatsApp"}.get(channel, channel)


# ============================================================
# BUILDING MESSAGES (pure functions: no database, no network)
# ============================================================

def _values(row, now=None, relative=False, cfg=NOTIFY):
    from datetime import date as _date, time as _time

    day = _date.fromisoformat(row["date"])
    t = _time.fromisoformat(row["time"])
    return {"brand": cfg["brand"], "guests": row["guests"], "when": when_text(day, t, now if relative else None),
            "id": row["booking_id"], "phone": cfg["phone"]}


def _message(kind, row, now, send_after=None, relative=False, cfg=NOTIFY):
    channel = row.get("notify_channel", "sms")
    if channel not in ("sms", "whatsapp"):
        return None
    try:
        to = to_e164(row["phone"])
    except ValueError:
        return None
    values = _values(row, now, relative, cfg)
    template = (SMS if channel == "sms" else WHATSAPP)[kind]
    return {
        "booking_id": row["booking_id"], "kind": kind, "channel": channel, "to_phone": to,
        "body": template.format(**values), "variables": [str(values[k]) for k in TEMPLATE_ORDER],
        "send_after": send_after, "dedupe_key": f"{row['booking_id']}:{row['version']}:{kind}:{channel}",
    }


def _reminder(row, now, cfg):
    from datetime import date as _date, time as _time

    start = datetime.combine(_date.fromisoformat(row["date"]), _time.fromisoformat(row["time"]), tzinfo=now.tzinfo)
    due = start - timedelta(hours=cfg["reminder_hours_before"])
    if due <= now:   # too late for a reminder to be useful
        return None
    return _message("reminder", row, now, send_after=due, relative=False, cfg=cfg)


def _present(messages):
    return [m for m in messages if m]


def on_created(now, cfg=NOTIFY):
    """Outbox builder for storage.create_booking: a confirmation now, and a reminder before the booking."""
    return lambda row: _present([_message("confirmation", row, now, cfg=cfg), _reminder(row, now, cfg)])


def on_changed(now, cfg=NOTIFY):
    """Outbox builder for storage.update_booking: cancellation notice, or change notice plus a new reminder."""
    def build(old, new):
        if new["status"] == "cancelled":
            return _present([_message("cancelled", new, now, cfg=cfg)])
        return _present([_message("modified", new, now, cfg=cfg), _reminder(new, now, cfg)])
    return build


# ============================================================
# PROVIDERS
# ============================================================

@dataclass
class SendResult:
    ok: bool
    provider_message_id: str = None
    error: str = None
    permanent: bool = False    # True: retrying cannot help (bad number, unsupported channel)


class LogProvider:
    """Development: record what WOULD be sent. Sends nothing, so the bot never claims a message was sent."""

    name = "log"
    is_real = False

    def send(self, message):
        logger.info("[notification:%s] to %s: %s", message["channel"], mask(message["to_phone"]), message["body"])
        return SendResult(ok=True, provider_message_id="log-" + str(message["id"]))


class TwilioProvider:
    """Twilio Programmable Messaging over HTTPS (stdlib only). SMS and WhatsApp."""

    name = "twilio"
    is_real = True

    def __init__(self, account_sid, auth_token, sms_from=None, messaging_service_sid=None, whatsapp_from=None,
                 api_base="https://api.twilio.com", content_sids=None, timeout=10):
        self.account_sid, self.auth_token = account_sid, auth_token
        self.sms_from, self.messaging_service_sid, self.whatsapp_from = sms_from, messaging_service_sid, whatsapp_from
        self.api_base = api_base.rstrip("/")
        self.content_sids = content_sids or {}
        self.timeout = timeout

    def _form(self, message):
        if message["channel"] == "whatsapp":
            if not self.whatsapp_from:
                raise ValueError("WhatsApp sender is not configured (TWILIO_WHATSAPP_FROM)")
            form = {"To": f"whatsapp:{message['to_phone']}", "From": f"whatsapp:{self.whatsapp_from}"}
            content_sid = self.content_sids.get(message["kind"])
            if content_sid and message.get("variables"):
                values = json.loads(message["variables"]) if isinstance(message["variables"], str) else message["variables"]
                form["ContentSid"] = content_sid
                form["ContentVariables"] = json.dumps({str(i): v for i, v in enumerate(values, start=1)})
            else:
                form["Body"] = message["body"]
            return form
        if not (self.sms_from or self.messaging_service_sid):
            raise ValueError("SMS sender is not configured (TWILIO_SMS_FROM or TWILIO_MESSAGING_SERVICE_SID)")
        form = {"To": message["to_phone"], "Body": message["body"]}
        if self.messaging_service_sid:
            form["MessagingServiceSid"] = self.messaging_service_sid
        else:
            form["From"] = self.sms_from
        return form

    def send(self, message):
        try:
            form = self._form(message)
        except ValueError as error:
            return SendResult(ok=False, error=str(error), permanent=True)
        url = f"{self.api_base}/2010-04-01/Accounts/{self.account_sid}/Messages.json"
        credentials = base64.b64encode(f"{self.account_sid}:{self.auth_token}".encode()).decode()
        request = urllib.request.Request(
            url, data=urllib.parse.urlencode(form).encode(), method="POST",
            headers={"Authorization": f"Basic {credentials}", "Content-Type": "application/x-www-form-urlencoded"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode() or "{}")
            return SendResult(ok=True, provider_message_id=data.get("sid"))
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                body = json.loads(error.read().decode() or "{}")
                detail = f" (code {body.get('code')}: {body.get('message')})"
            except ValueError:
                pass
            # 4xx = our request is wrong (invalid number, unsubscribed, bad template): retrying cannot help.
            # 429 and 5xx = Twilio is busy or down: try again later.
            permanent = 400 <= error.code < 500 and error.code != 429
            return SendResult(ok=False, error=f"HTTP {error.code}{detail}", permanent=permanent)
        except (urllib.error.URLError, TimeoutError, OSError) as error:   # network trouble: always worth retrying
            return SendResult(ok=False, error=f"{type(error).__name__}: {str(error)[:120]}", permanent=False)


def get_provider(environ=None):
    """The configured provider, or None when notifications are off."""
    environ = os.environ if environ is None else environ
    name = (environ.get("NOTIFY_PROVIDER") or "").strip().lower()
    if name == "log":
        return LogProvider()
    if name == "twilio":
        sid, token = environ.get("TWILIO_ACCOUNT_SID"), environ.get("TWILIO_AUTH_TOKEN")
        sms_from, service = environ.get("TWILIO_SMS_FROM"), environ.get("TWILIO_MESSAGING_SERVICE_SID")
        wa_from = environ.get("TWILIO_WHATSAPP_FROM")
        if not (sid and token and (sms_from or service or wa_from)):
            logger.warning("NOTIFY_PROVIDER=twilio but the Twilio settings are incomplete: notifications are off")
            return None
        return TwilioProvider(
            sid, token, sms_from=sms_from, messaging_service_sid=service, whatsapp_from=wa_from,
            api_base=environ.get("TWILIO_API_BASE", "https://api.twilio.com"),
            content_sids={k: environ[f"TWILIO_WA_TEMPLATE_{k.upper()}"] for k in SMS_KINDS
                          if environ.get(f"TWILIO_WA_TEMPLATE_{k.upper()}")})
    return None


# ============================================================
# SENDING
# ============================================================

def dispatch_pending(store, provider, now=None, limit=20, cfg=NOTIFY):
    """
    Send the messages that are due. Never raises for a provider problem.
    Returns counts: {"sent", "retry", "failed"}.
    """
    from reservation import now_ist

    now = now or now_ist()
    counts = {"sent": 0, "retry": 0, "failed": 0}
    for message in store.claim_due_messages(now, limit, cfg["lease_seconds"]):
        try:
            result = provider.send(message)
        except Exception as error:   # noqa: BLE001 - a buggy provider must not strand a leased message
            result = SendResult(ok=False, error=f"{type(error).__name__}: {str(error)[:120]}")
        if result.ok:
            store.mark_sent(message["id"], now, provider.name, result.provider_message_id)
            counts["sent"] += 1
        elif result.permanent or message["attempts"] >= cfg["max_attempts"]:
            store.mark_failed(message["id"], result.error, provider.name)
            counts["failed"] += 1
        else:
            delays = cfg["retry_minutes"]
            retry_at = now + timedelta(minutes=delays[min(message["attempts"] - 1, len(delays) - 1)])
            store.mark_retry(message["id"], retry_at, result.error, provider.name)
            counts["retry"] += 1
    return counts


_kick_lock = threading.Lock()


def kick_async(store, provider):
    """Send due messages in a background thread so the chat reply is not delayed."""
    if provider is None or not _kick_lock.acquire(blocking=False):
        return None

    def work():
        try:
            dispatch_pending(store, provider)
        except Exception as error:   # noqa: BLE001 - background work must never raise into the app
            logger.warning("notification dispatch failed: %s", type(error).__name__)
        finally:
            _kick_lock.release()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def guest_line(row, provider):
    """The sentence the chat adds to a confirmation, or '' when nothing real will be sent."""
    channel = row.get("notify_channel", "sms")
    if provider is None or not provider.is_real or channel not in ("sms", "whatsapp"):
        return ""
    try:
        return f"📨 A confirmation is on its way by {channel_label(channel)} to {mask(to_e164(row['phone']))}."
    except ValueError:
        return ""
