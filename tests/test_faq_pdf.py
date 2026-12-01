"""Checks that the FAQ PDF is parseable and consistent with the rest of the app."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faq_loader import load_faq_pairs, parse_faq_pairs, split_question_answer  # noqa: E402
from reservation import CONFIG, fmt_time  # noqa: E402

PDF_PATH = Path(__file__).resolve().parent.parent / "The-Daily-Dish-FAQ.pdf"


@pytest.fixture(scope="module")
def faqs():
    return [split_question_answer(p) for p in load_faq_pairs(str(PDF_PATH))]


def answer_to(faqs, keyword):
    for question, answer in faqs:
        if keyword in question:
            return answer
    pytest.fail(f"no FAQ question contains {keyword!r}")


# ---------- parser ----------

def test_parser_handles_numbers_followed_by_q_words():
    text = (
        "1. Q: Cake fee? A: The fee is Rs. 500. Quick payment is fine. "
        "Section: Next 2. Q: Wi-Fi? A: Yes."
    )
    pairs = parse_faq_pairs(text)
    assert len(pairs) == 2
    assert "Quick payment is fine." in pairs[0]  # original case kept
    assert "section:" not in pairs[0].lower()  # heading is not glued to the answer


# ---------- the real PDF ----------

def test_all_faqs_found(faqs):
    assert len(faqs) == 31
    for question, answer in faqs:
        assert question.endswith("?")
        assert len(answer) > 15


def test_no_section_headings_inside_answers(faqs):
    assert all("section:" not in a.lower() for _, a in faqs)
    assert all(a.rstrip().endswith((".", "!")) for _, a in faqs)


def test_hours_match_reservation_rules(faqs):
    """If someone edits the FAQ hours or CONFIG, this fails until they agree."""
    answer = answer_to(faqs, "hours of operation")
    for _, start, end in CONFIG["windows"]:
        assert fmt_time(start).upper() in answer.upper()
        assert fmt_time(end).upper() in answer.upper()


def test_party_size_matches_config(faqs):
    assert str(CONFIG["max_party"]) in answer_to(faqs, "largest party size")


def test_advance_booking_matches_config(faqs):
    assert str(CONFIG["max_days_ahead"]) in answer_to(faqs, "make a reservation")


def test_indian_content_present(faqs):
    text = " ".join(a for _, a in faqs).lower()
    for word in ("jain", "gst", "biryani"):
        assert word in text
    # leftovers from the old American FAQ must be gone
    for word in ("(555)", "doordash", "uber eats", "$"):
        assert word not in text


def test_unverified_claims_were_removed_from_the_faq(faqs):
    """The sample FAQ must not state an address, a phone number, a payment method, a delivery partner or a tax rate."""
    text = " ".join(a for _, a in faqs).lower()
    for phrase in ("+91", "1234 5678", "culinary avenue", "foodie nagar", "swiggy", "zomato", "upi", "complimentary valet",
                   "5 percent", "rs. 500", "gloves", "hairnet", "complimentary"):
        assert phrase not in text, phrase
