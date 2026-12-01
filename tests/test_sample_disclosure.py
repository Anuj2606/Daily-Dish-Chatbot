"""
Sample-data disclosure and unsupported-claims audit.

Everything the restaurant "says" in this project is illustrative sample data. These tests make sure that
  * guests are told so (a banner once per session, a footer on every FAQ / generated answer),
  * no placeholder phone number or address reaches a guest, and none can come back unnoticed,
  * the documents, FAQ and menu make no claim about kitchen practice, sourcing, hygiene, accessibility, charges or
    policies that no source in this repository states.
"""

import csv
import glob
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import canned_replies  # noqa: E402
from faq_loader import load_faq_pairs, split_question_answer  # noqa: E402
from test_app_allergy_flow import _build, say  # noqa: E402,F401  (real Streamlit app, temporary database)

import os  # noqa: E402

FAQ_PATH = str(ROOT / "The-Daily-Dish-FAQ.pdf")
DOCS = {Path(p).name: Path(p).read_text(encoding="utf-8") for p in sorted(glob.glob(str(ROOT / "knowledge" / "*.md")))}
FAQ_ANSWERS = [split_question_answer(t)[1] for t in load_faq_pairs(FAQ_PATH)]
MENU = list(csv.DictReader(open(ROOT / "menu.csv", newline="", encoding="utf-8")))

# ---------------------------------------------------------------------------
# static audit: placeholders and unsupported claims
# ---------------------------------------------------------------------------

PLACEHOLDERS = ["1234 5678", "culinary avenue", "foodie nagar", "411001"]

# Claims the project has no source for. Each is a phrase an earlier version of the sample text asserted.
UNSUPPORTED = [
    # kitchen practice, hygiene, sourcing, ingredients
    "gloves", "hairnet", "cleaning schedule", "grinds spices", "in house", "local markets", "dairy in pune",
    "delivered fresh", "fresh on the day", "refined oil", "mustard oil", "made fresh every morning", "small batches",
    "head chef", "lit before", "cooked overnight", "never pre-cooked", "baked fresh", "microwave-safe", "sealed containers",
    # facilities and access
    "fully wheelchair accessible", "ramp at the entrance", "accessible restroom", "complimentary", "valet parking at",
    "garden courtyard", "air-conditioned", "high chairs are available", "restrooms are on",
    # money and policy
    "5 percent", "rs. 500", "no service charge", "do not charge any service charge", "upi", "swiggy", "zomato",
    "google pay", "phonepe", "valid for 6 months", "no charge for cancelling", "treated as a no-show", "15 minutes after",
    "smart casual", "beachwear", "service animals", "smoking is not permitted", "do not serve alcohol",
    "events coordinator", "hold a table", "hold reserved tables",
]


def test_every_document_is_flagged_as_sample_data():
    for name, text in DOCS.items():
        assert re.search(r"^sample: true$", text, re.M), name


@pytest.mark.parametrize("name", sorted(DOCS))
def test_no_placeholder_contact_details_or_unsupported_claims_in_documents(name):
    low = DOCS[name].lower()
    for phrase in PLACEHOLDERS + ["+91"]:
        assert phrase not in low, (name, phrase)
    for phrase in UNSUPPORTED:
        assert phrase not in low, (name, phrase)


def test_no_placeholder_contact_details_or_unsupported_claims_in_the_faq():
    text = " ".join(FAQ_ANSWERS).lower()
    for phrase in PLACEHOLDERS + ["+91"] + UNSUPPORTED:
        assert phrase not in text, phrase


def test_menu_descriptions_make_no_freshness_or_sourcing_claims():
    for row in MENU:
        desc = row["description"].lower()
        for word in ("fresh", "freshly", "overnight", "seasonal", "alphonso", "organic", "farm", "local", "homemade", "house-made"):
            assert not re.search(rf"\b{word}\b", desc), (row["name"], word)


def test_no_guest_facing_source_file_contains_the_placeholder_phone_or_address():
    """Code, documents, FAQ source and data files; tests and generated reports may name them in order to forbid them."""
    paths = [p for p in ROOT.glob("*.py")] + [ROOT / "scripts" / "build_faq_pdf.py", ROOT / "menu.csv"] \
        + list((ROOT / "knowledge").glob("*.md")) + [ROOT / "data" / "kb_chunks.jsonl"]
    for path in paths:
        low = path.read_text(encoding="utf-8").lower()
        for phrase in PLACEHOLDERS:
            # canned_replies.py is allowed to hold the retired number so that guards and tests can check its absence
            if path.name == "canned_replies.py" and phrase == "1234 5678":
                continue
            assert phrase not in low, (path.name, phrase)


def test_the_chunk_file_matches_the_documents_and_faq():
    chunks_text = (ROOT / "data" / "kb_chunks.jsonl").read_text(encoding="utf-8").lower()
    for phrase in PLACEHOLDERS + ["+91"] + UNSUPPORTED:
        assert phrase not in chunks_text, phrase


def test_the_phone_number_is_never_invented(monkeypatch):
    monkeypatch.delenv("DAILY_DISH_PHONE", raising=False)
    import importlib
    try:
        importlib.reload(canned_replies)
        assert canned_replies.RESTAURANT_PHONE == ""
        assert "contact the restaurant" in canned_replies.CALL_US
        import notifications
        assert not re.search(r"\d{5}", notifications.NOTIFY["phone"])
    finally:
        importlib.reload(canned_replies)


def test_notification_texts_carry_no_invented_number():
    import notifications
    for table in (notifications.SMS, notifications.WHATSAPP):
        for name, template in table.items():
            text = template.format(brand="Daily Dish", guests=2, when="Fri 8 pm", id="DD-1", phone=notifications.NOTIFY["phone"])
            assert "1234" not in text and "+91" not in text, name
            if "{phone}" in template:
                assert "call the restaurant" in text.lower(), name


def test_booking_confirmation_makes_no_hold_time_promise():
    text = (ROOT / "reservation.py").read_text(encoding="utf-8")
    assert "hold your table" not in text and "15 minutes after" not in text


# ---------------------------------------------------------------------------
# the app: banner once, footer on every FAQ / generated answer
# ---------------------------------------------------------------------------

@pytest.fixture
def app(tmp_path, monkeypatch):
    at, old = _build(tmp_path, monkeypatch)
    yield at
    os.chdir(old)


def test_the_sample_banner_is_shown_once_until_dismissed(app):
    assert len(app.info) == 1 and "Sample data" in app.info[0].value and "not verified" in app.info[0].value.replace("has not verified", "not verified")
    say(app, "what are your opening hours?")
    assert len(app.info) == 1                                                  # still there while undismissed
    next(b for b in app.button if b.key == "sample_banner_ok").click().run()
    assert not app.exception and not app.info
    say(app, "any jain options")
    assert not app.info                                                       # stays dismissed for the session


def test_every_faq_answer_carries_the_sample_footer(app):
    text, caption = say(app, "what are your opening hours?")
    assert "Intent: faq" in caption and text.endswith(canned_replies.SAMPLE_FOOTER)
    text, _ = say(app, "do you have parking available?")
    assert "do not say whether parking" in text and canned_replies.SAMPLE_FOOTER in text
    assert text.count(canned_replies.SAMPLE_FOOTER) == 1


def test_a_chosen_did_you_mean_option_also_carries_the_footer(app):
    app.chat_input[0].set_value("gst alag se judta hai kya").run()
    options = [b for b in app.button if b.key and b.key.startswith("option_")]
    assert options, "this question should offer 'did you mean' options"
    options[0].click().run()
    assert not app.exception
    last = " ".join(m.value for m in app.chat_message[-1].markdown)
    assert canned_replies.SAMPLE_FOOTER in last


def test_canned_smalltalk_booking_and_allergy_replies_carry_no_sample_footer(app):
    for message in ["hello", "thank you so much", "I am allergic to peanuts"]:
        text, _ = say(app, message)
        assert canned_replies.SAMPLE_FOOTER not in text, message
