"""
Send the SMS / WhatsApp messages that are due (confirmations that failed once, and reminders).

    python scripts/send_notifications.py                 # one pass, then exit (for cron / a scheduled job)
    python scripts/send_notifications.py --loop 60       # keep running, one pass every 60 seconds

Why this exists: a booking queues its confirmation and a reminder in the database. The chat app sends
confirmations itself right away, but a REMINDER is due hours later and a Streamlit app has no scheduler, so
something must run this regularly. Free options: the scheduled GitHub Actions job in
.github/workflows/notify.yml, a cron entry on any server, or a worker process on your host.

Needs the same DATABASE_URL as the app and the NOTIFY_PROVIDER settings (see notifications.py).
With no provider configured it does nothing and exits 0, so a scheduled job is harmless before you set it up.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import notifications  # noqa: E402
from storage import get_store  # noqa: E402


def run_once(store, provider, limit=50):
    counts = notifications.dispatch_pending(store, provider, limit=limit)
    pending = len(store.outbox_rows(status="pending"))
    print(f"sent {counts['sent']}, will retry {counts['retry']}, failed {counts['failed']}; still pending: {pending}")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0, help="seconds between passes (0 = one pass and exit)")
    ap.add_argument("--limit", type=int, default=50, help="messages per pass")
    args = ap.parse_args(argv)

    provider = notifications.get_provider()
    if provider is None:
        print("No notification provider configured (NOTIFY_PROVIDER): nothing to do.")
        return 0
    store = get_store()
    print(f"provider: {provider.name}")
    while True:
        run_once(store, provider, args.limit)
        if not args.loop:
            return 0
        time.sleep(args.loop)


if __name__ == "__main__":
    sys.exit(main())
