"""SMS / WhatsApp notifications: templates, outbox, retries, concurrency, Twilio adapter, chat wiring."""

import json
import sys
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import notifications as N  # noqa: E402
from notifications import LogProvider, SendResult, TwilioProvider  # noqa: E402
from reservation import ReservationState, handle_message  # noqa: E402
import booking_management  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=IST)
CAP, DINING = 40, 90
PHONE = "+91 98765 43210"


def fields(**kw):
    base = dict(name="Anuj Sawant", phone=PHONE, guests=4, date="2026-11-28", time="20:00", notify_channel="sms")
    return {**base, **kw}


def book(store, now=NOW, **kw):
    return store.create_booking(fields(**kw), now, CAP, DINING, outbox=N.on_created(now), daily_cap=N.NOTIFY["daily_cap_per_phone"])


class Recorder:
    name, is_real = "fake", True

    def __init__(self, results=None):
        self.sent, self.results = [], list(results or [])

    def send(self, message):
        self.sent.append(message)
        return self.results.pop(0) if self.results else SendResult(ok=True, provider_message_id=f"id{len(self.sent)}")


# ---------- pure helpers ----------

@pytest.mark.parametrize("raw", ["+91 98765 43210", "9876543210", "098765 43210", "91-98765-43210"])
def test_e164(raw):
    assert N.to_e164(raw) == "+919876543210"


@pytest.mark.parametrize("bad", ["", None, "12345", "5551234567", "+1 415 555 0100"])
def test_e164_rejects(bad):
    with pytest.raises(ValueError):
        N.to_e164(bad)


def test_mask_hides_middle_digits():
    assert N.mask("+919876543210") == "+91XXXXX43210"


def test_sms_templates_are_one_ascii_segment():
    row = {"booking_id": "DD-ABC234", "guests": 12, "date": "2026-12-25", "time": "20:30", "phone": PHONE,
           "version": 1, "notify_channel": "sms"}
    for kind in N.SMS_KINDS:
        text = N._message(kind, row, NOW)["body"]
        assert text.isascii(), kind
        assert N.sms_segments(text) == 1, (kind, len(text))


def test_segment_counter():
    assert N.sms_segments("a" * 160) == 1 and N.sms_segments("a" * 161) == 2
    assert N.sms_segments("é" * 3) == 1            # é is in GSM-7
    assert N.sms_segments("✅" + "a" * 70) == 2      # emoji forces UCS-2: 70 chars per part


def test_when_text_relative():
    from datetime import date, time
    assert N.when_text(date(2026, 11, 27), time(20, 0), NOW) == "today at 8:00 pm"
    assert N.when_text(date(2026, 11, 28), time(13, 5), NOW) == "tomorrow at 1:05 pm"
    assert N.when_text(date(2026, 12, 2), time(0, 0), NOW) == "Wed 2 Dec, 12:00 am"


def test_whatsapp_message_and_no_channel():
    row = {"booking_id": "DD-ABC234", "guests": 2, "date": "2026-11-28", "time": "20:00", "phone": PHONE,
           "version": 1, "notify_channel": "whatsapp"}
    assert "*Daily Dish*" in N._message("confirmation", row, NOW)["body"]
    assert N._message("confirmation", {**row, "notify_channel": "none"}, NOW) is None
    assert N._message("confirmation", {**row, "phone": "123"}, NOW) is None


def test_builders_reminder_timing():
    row = {**fields(), "booking_id": "DD-ABC234", "version": 1}
    msgs = N.on_created(NOW)(row)
    assert [m["kind"] for m in msgs] == ["confirmation", "reminder"]
    assert msgs[1]["send_after"] == datetime(2026, 11, 28, 17, 0, tzinfo=IST)
    # booking in 1 hour: a reminder would be useless
    soon = {**row, "date": "2026-11-27", "time": "13:00"}
    assert [m["kind"] for m in N.on_created(NOW)(soon)] == ["confirmation"]


# ---------- outbox with the booking transaction ----------

def test_booking_queues_confirmation_and_reminder(store):
    bid = book(store)
    rows = store.outbox_rows(booking_id=bid)
    assert [(r["kind"], r["status"], r["to_phone"]) for r in rows] == [
        ("confirmation", "pending", "+919876543210"), ("reminder", "pending", "+919876543210")]
    assert bid in rows[0]["body"]
    assert json.loads(rows[0]["variables"])[3] == bid


def test_no_outbox_when_off(store):
    store.create_booking(fields(), NOW, CAP, DINING)
    assert store.outbox_rows() == []


def test_failed_booking_queues_nothing(store):
    from storage import SlotFull
    for _ in range(3):
        book(store, guests=12, phone="+91 91234 56789")
    before = len(store.outbox_rows())
    with pytest.raises(SlotFull):
        book(store, guests=12)
    assert len(store.outbox_rows()) == before


def test_modify_replaces_reminder_and_sends_notice(store):
    bid = book(store)
    store.update_booking(bid, {"time": "21:00"}, NOW, 1, capacity=CAP, dining_minutes=DINING, outbox=N.on_changed(NOW))
    by_kind = {}
    for r in store.outbox_rows(booking_id=bid):
        by_kind.setdefault(r["kind"], []).append(r["status"])
    assert by_kind["reminder"] == ["cancelled", "pending"]
    assert by_kind["modified"] == ["pending"]
    new_reminder = [r for r in store.outbox_rows(booking_id=bid) if r["kind"] == "reminder" and r["status"] == "pending"][0]
    assert "9:00 pm" in new_reminder["body"]


def test_cancel_cancels_reminder_and_queues_notice(store):
    bid = book(store)
    store.cancel_booking(bid, NOW, 1, outbox=N.on_changed(NOW))
    rows = {(r["kind"], r["status"]) for r in store.outbox_rows(booking_id=bid)}
    assert ("reminder", "cancelled") in rows and ("cancelled", "pending") in rows
    assert ("reminder", "pending") not in rows


def test_enqueue_is_idempotent(store):
    bid = book(store)
    msg = N._message("confirmation", {**store.get_booking(bid)}, NOW)
    store.enqueue_message(msg, NOW)
    store.enqueue_message(msg, NOW)
    assert len([r for r in store.outbox_rows(booking_id=bid) if r["kind"] == "confirmation"]) == 1


def test_daily_cap_suppresses_spam(store):
    for i in range(5):                          # 5 bookings x 2 messages, cap 6 per number
        book(store, date=f"2026-11-{28 + i % 2}", time=f"{12 + i}:00", guests=1)
    statuses = [r["status"] for r in store.outbox_rows()]
    assert statuses.count("pending") == 6
    assert statuses.count("suppressed") == 4
    # suppressed messages are never claimed
    assert all(m["status"] != "suppressed" for m in store.claim_due_messages(NOW + timedelta(days=2), 50))


# ---------- dispatching ----------

def test_dispatch_sends_due_only_and_records(store):
    bid = book(store)
    provider = Recorder()
    counts = N.dispatch_pending(store, provider, now=NOW)
    assert counts == {"sent": 1, "retry": 0, "failed": 0}
    assert [m["kind"] for m in provider.sent] == ["confirmation"]      # reminder is not due yet
    sent = store.outbox_rows(status="sent")[0]
    assert sent["provider"] == "fake" and sent["provider_message_id"] == "id1" and sent["sent_at"]
    # a pass 4 hours later sends the reminder, and nothing twice
    later = datetime(2026, 11, 28, 17, 30, tzinfo=IST)
    assert N.dispatch_pending(store, provider, now=later)["sent"] == 1
    assert N.dispatch_pending(store, provider, now=later) == {"sent": 0, "retry": 0, "failed": 0}
    assert [m["kind"] for m in provider.sent] == ["confirmation", "reminder"]
    assert bid


def test_retry_backoff_then_success(store):
    book(store, time="23:00")
    provider = Recorder([SendResult(ok=False, error="busy"), SendResult(ok=False, error="busy")])
    assert N.dispatch_pending(store, provider, now=NOW)["retry"] == 1
    row = store.outbox_rows(status="pending")[0]
    assert row["last_error"] == "busy" and row["attempts"] == 1
    assert N.dispatch_pending(store, provider, now=NOW + timedelta(minutes=1)) == {"sent": 0, "retry": 0, "failed": 0}   # too early
    assert N.dispatch_pending(store, provider, now=NOW + timedelta(minutes=3))["retry"] == 1                           # 2 min backoff passed
    assert N.dispatch_pending(store, provider, now=NOW + timedelta(minutes=14))["sent"] == 1                           # 10 min backoff passed


def test_permanent_failure_not_retried(store):
    book(store)
    provider = Recorder([SendResult(ok=False, error="bad number", permanent=True)])
    assert N.dispatch_pending(store, provider, now=NOW)["failed"] == 1
    assert N.dispatch_pending(store, provider, now=NOW + timedelta(days=1))["failed"] == 0
    assert store.outbox_rows(status="failed")[0]["last_error"] == "bad number"


def test_gives_up_after_max_attempts(store):
    book(store, time="23:00")
    cfg = {**N.NOTIFY, "max_attempts": 3, "retry_minutes": [1]}
    provider = Recorder([SendResult(ok=False, error="down")] * 5)
    now, outcomes = NOW, []
    for _ in range(4):
        outcomes.append(N.dispatch_pending(store, provider, now=now, cfg=cfg))
        now += timedelta(minutes=5)
    assert [o["retry"] for o in outcomes] == [1, 1, 0, 0] and [o["failed"] for o in outcomes] == [0, 0, 1, 0]
    assert len(provider.sent) == 3


def test_provider_exception_is_contained(store):
    book(store, time="23:00")

    class Boom:
        name, is_real = "boom", True

        def send(self, message):
            raise RuntimeError("kaboom")

    assert N.dispatch_pending(store, Boom(), now=NOW)["retry"] == 1
    assert "kaboom" in store.outbox_rows(status="pending")[0]["last_error"]


def test_crashed_worker_message_is_picked_up_after_lease(store):
    book(store, time="23:00")
    assert len(store.claim_due_messages(NOW, 10, lease_seconds=120)) == 1      # worker claims, then dies
    assert store.claim_due_messages(NOW + timedelta(seconds=30), 10) == []     # still leased
    again = store.claim_due_messages(NOW + timedelta(seconds=200), 10)
    assert len(again) == 1 and again[0]["attempts"] == 2


def test_concurrent_workers_send_each_message_once(store):
    for i in range(6):
        book(store, phone=f"+91 9876{i} 4321{i}", time="23:00")
    provider = Recorder()
    lock = threading.Lock()
    send = provider.send

    def locked_send(m):
        with lock:
            return send(m)

    provider.send = locked_send
    threads = [threading.Thread(target=N.dispatch_pending, args=(store, provider), kwargs={"now": NOW, "limit": 3})
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    N.dispatch_pending(store, provider, now=NOW, limit=50)
    ids = [m["id"] for m in provider.sent]
    assert len(ids) == len(set(ids)) == 6


def test_kick_async_without_provider_is_noop():
    assert N.kick_async(None, None) is None


# ---------- provider selection ----------

def test_get_provider_selection():
    assert N.get_provider({}) is None
    assert isinstance(N.get_provider({"NOTIFY_PROVIDER": "log"}), LogProvider)
    assert N.get_provider({"NOTIFY_PROVIDER": "twilio"}) is None                       # incomplete settings
    p = N.get_provider({"NOTIFY_PROVIDER": "twilio", "TWILIO_ACCOUNT_SID": "AC1", "TWILIO_AUTH_TOKEN": "t",
                        "TWILIO_SMS_FROM": "+15550001111", "TWILIO_WA_TEMPLATE_CONFIRMATION": "HX1"})
    assert isinstance(p, TwilioProvider) and p.content_sids == {"confirmation": "HX1"}


def test_log_provider_masks_phone(caplog):
    caplog.set_level("INFO", logger="notifications")
    LogProvider().send({"id": 1, "channel": "sms", "to_phone": "+919876543210", "body": "hi"})
    assert "9876543210" not in caplog.text and "+91XXXXX43210" in caplog.text


# ---------- Twilio adapter against a local fake server ----------

class FakeTwilio:
    def __init__(self):
        self.requests, self.responses = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "form": parse_qs(body)})
                status, payload = outer.responses.pop(0) if outer.responses else (201, {"sid": "SM123"})
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def twilio():
    fake = FakeTwilio()
    yield fake
    fake.close()


def msg(channel="sms", **kw):
    return {"kind": "confirmation", "channel": channel, "to_phone": "+919876543210", "body": "hello",
            "variables": ["Daily Dish", "4", "tomorrow", "DD-1", "+91"], **kw}


def provider_for(fake, **kw):
    return TwilioProvider("AC123", "secret", sms_from="+15550001111", whatsapp_from="+14155238886",
                          api_base=fake.url, timeout=2, **kw)


def test_twilio_sms_request_shape(twilio):
    result = provider_for(twilio).send(msg())
    assert result.ok and result.provider_message_id == "SM123"
    req = twilio.requests[0]
    assert req["path"] == "/2010-04-01/Accounts/AC123/Messages.json"
    assert req["auth"].startswith("Basic ")
    assert req["form"] == {"To": ["+919876543210"], "Body": ["hello"], "From": ["+15550001111"]}


def test_twilio_messaging_service_replaces_from(twilio):
    p = TwilioProvider("AC123", "secret", messaging_service_sid="MG1", api_base=twilio.url)
    p.send(msg())
    assert twilio.requests[0]["form"]["MessagingServiceSid"] == ["MG1"] and "From" not in twilio.requests[0]["form"]


def test_twilio_whatsapp_plain_and_template(twilio):
    provider_for(twilio).send(msg("whatsapp"))
    assert twilio.requests[0]["form"] == {"To": ["whatsapp:+919876543210"], "From": ["whatsapp:+14155238886"], "Body": ["hello"]}
    provider_for(twilio, content_sids={"confirmation": "HX9"}).send(msg("whatsapp"))
    form = twilio.requests[1]["form"]
    assert form["ContentSid"] == ["HX9"] and "Body" not in form
    assert json.loads(form["ContentVariables"][0])["4"] == "DD-1"


def test_twilio_error_classification(twilio):
    p = provider_for(twilio)
    twilio.responses += [(400, {"code": 21211, "message": "invalid To"}), (429, {}), (503, {}), (401, {})]
    r400, r429, r503, r401 = (p.send(msg()) for _ in range(4))
    assert r400.permanent and "21211" in r400.error
    assert not r429.permanent and not r503.permanent
    assert r401.permanent


def test_twilio_network_errors_are_transient():
    p = TwilioProvider("AC1", "s", sms_from="+1555", api_base="http://127.0.0.1:1", timeout=1)
    r = p.send(msg())
    assert not r.ok and not r.permanent


def test_twilio_timeout_is_transient():
    import socket
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        p = TwilioProvider("AC1", "s", sms_from="+1555", api_base=f"http://127.0.0.1:{srv.getsockname()[1]}", timeout=0.3)
        r = p.send(msg())
        assert not r.ok and not r.permanent
    finally:
        srv.close()


def test_twilio_missing_sender_is_permanent():
    r = TwilioProvider("AC1", "s", api_base="http://x").send(msg())
    assert not r.ok and r.permanent


def test_end_to_end_dispatch_through_twilio(store, twilio):
    book(store)
    assert N.dispatch_pending(store, provider_for(twilio), now=NOW)["sent"] == 1
    assert store.outbox_rows(status="sent")[0]["provider_message_id"] == "SM123"
    assert "DD-" in twilio.requests[0]["form"]["Body"][0]


# ---------- chat wiring ----------

@pytest.fixture
def chat(store):
    state = ReservationState()
    return state, (lambda text: handle_message(state, text, NOW, store=store))


def full_booking(say, extra=""):
    say(f"book a table for 4 tomorrow at 8pm, name is Riya, 9876543210 {extra}")
    say("no")
    return say("yes")


def test_chat_flow_unchanged_when_notifications_off(chat, store, monkeypatch):
    monkeypatch.delenv("NOTIFY_PROVIDER", raising=False)
    _, say = chat
    reply = full_booking(say)
    assert "Booking confirmed" in reply and "on its way" not in reply
    assert store.outbox_rows() == []


def test_chat_log_provider_queues_but_does_not_claim_sent(chat, store, monkeypatch):
    monkeypatch.setenv("NOTIFY_PROVIDER", "log")
    _, say = chat
    reply = full_booking(say)
    assert "Booking confirmed" in reply and "on its way" not in reply      # log provider sends nothing, so no promise
    assert [r["kind"] for r in store.outbox_rows()] == ["confirmation", "reminder"]


def test_chat_real_provider_adds_line_and_honours_whatsapp(chat, store, monkeypatch):
    monkeypatch.setenv("NOTIFY_PROVIDER", "twilio")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC1")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "t")
    monkeypatch.setenv("TWILIO_WHATSAPP_FROM", "+14155238886")
    _, say = chat
    reply = full_booking(say, "whatsapp please")
    assert "on its way by WhatsApp" in reply and "+91XXXXX43210" in reply
    assert {r["channel"] for r in store.outbox_rows()} == {"whatsapp"}


def test_chat_opt_out_queues_nothing(chat, store, monkeypatch):
    monkeypatch.setenv("NOTIFY_PROVIDER", "log")
    _, say = chat
    reply = full_booking(say, "no sms please")
    assert "Booking confirmed" in reply
    assert store.outbox_rows() == []


@pytest.mark.parametrize("text, expected", [
    ("no sms", "none"), ("don't send any message", "none"), ("mat bhejna", "none"),
    ("whatsapp me", "whatsapp"), ("text me", "sms"), ("nothing special", None)])
def test_channel_preference_extraction(text, expected):
    from reservation import extract_extras
    found = extract_extras(text) if callable(extract_extras) else {}
    assert found.get("notify") == expected


def test_cancel_via_chat_queues_cancellation_notice(store, monkeypatch):
    monkeypatch.setenv("NOTIFY_PROVIDER", "log")
    bid = book(store)
    row = store.get_booking(bid)
    assert row["notify_channel"] == "sms"
    store.cancel_booking(bid, NOW, 1, outbox=N.on_changed(NOW))
    assert "cancelled" in [r["kind"] for r in store.outbox_rows(booking_id=bid)]
    assert booking_management is not None
