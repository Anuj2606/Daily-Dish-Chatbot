import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import importlib  # noqa: E402

import canned_replies  # noqa: E402
from canned_replies import RETIRED_PLACEHOLDER_PHONE, canned_reply, smalltalk_reply  # noqa: E402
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


def test_complaint_reply_apologises_and_names_no_invented_number():
    reply = canned_reply("complaint")
    assert "sorry" in reply.lower() and "contact the restaurant manager directly" in reply
    assert RETIRED_PLACEHOLDER_PHONE not in reply and not re.search(r"\d{4}", reply)


def test_out_of_scope_and_clarify_list_what_the_bot_can_do():
    for intent in ("out_of_scope", "clarify"):
        reply = canned_reply(intent)
        assert "menu" in reply.lower() and "table" in reply.lower()


def test_no_guest_facing_canned_text_contains_the_retired_placeholder_phone():
    for intent in ("complaint", "out_of_scope", "clarify", "smalltalk"):
        assert RETIRED_PLACEHOLDER_PHONE not in canned_reply(intent, "hello") and "1234 5678" not in canned_reply(intent, "hello")
    assert "1234 5678" not in " ".join(load_faq_pairs(str(PDF)))


def test_a_phone_number_appears_only_when_the_operator_configures_one(monkeypatch):
    assert canned_replies.RESTAURANT_PHONE == ""                      # default: nothing invented
    monkeypatch.setenv("DAILY_DISH_PHONE", "+91 99999 00000")
    try:
        importlib.reload(canned_replies)
        assert "+91 99999 00000" in canned_replies.canned_reply("complaint")
    finally:
        monkeypatch.delenv("DAILY_DISH_PHONE")
        importlib.reload(canned_replies)
    assert canned_replies.RESTAURANT_PHONE == ""
