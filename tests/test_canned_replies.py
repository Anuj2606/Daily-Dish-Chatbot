import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canned_replies import RESTAURANT_PHONE, canned_reply, smalltalk_reply  # noqa: E402
from faq_loader import load_faq_pairs  # noqa: E402

PDF = Path(__file__).resolve().parent.parent / "The-Daily-Dish-FAQ.pdf"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("thanks a lot", "welcome"),
        ("dhanyavaad", "welcome"),
        ("ok bye", "Dhanyavaad"),
        ("who are you", "chatbot"),
        ("what can you do", "chatbot"),
        ("hello", "Namaste"),
        ("namaste", "Namaste"),
    ],
)
def test_smalltalk_variants(text, expected):
    assert expected in smalltalk_reply(text)


def test_complaint_reply_apologises_and_gives_phone():
    reply = canned_reply("complaint")
    assert "sorry" in reply.lower() and RESTAURANT_PHONE in reply


def test_out_of_scope_and_clarify_list_what_the_bot_can_do():
    for intent in ("out_of_scope", "clarify"):
        reply = canned_reply(intent)
        assert "menu" in reply.lower() and "table" in reply.lower()


def test_phone_matches_the_faq():
    faq_text = " ".join(load_faq_pairs(str(PDF)))
    assert RESTAURANT_PHONE in faq_text
