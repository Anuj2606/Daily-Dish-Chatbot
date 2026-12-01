"""
Fixed replies for intents that need no retrieval:
smalltalk, complaint, out_of_scope, and "clarify" (the model is unsure).

Pure functions, so they can be tested without Streamlit.
"""

import os
import re

# The restaurant's phone number is shown to guests ONLY when the operator configures a verified number
# (environment variable DAILY_DISH_PHONE). Nothing in this project invents one. Without it, replies say
# "contact the restaurant directly".
RESTAURANT_PHONE = os.environ.get("DAILY_DISH_PHONE", "").strip()

# The number this project used to ship as a sample. Retired: it must never appear in any guest-facing text.
# Kept only so tests and guards can check that it is absent.
RETIRED_PLACEHOLDER_PHONE = "+91 20 1234 5678"

CALL_US = f"call us on **{RESTAURANT_PHONE}**" if RESTAURANT_PHONE else "contact the restaurant directly"
CALL_MANAGER = f"call our manager on **{RESTAURANT_PHONE}**" if RESTAURANT_PHONE else "contact the restaurant manager directly"

# Sample-data disclosure. The restaurant's details in this project are illustrative and unverified. The banner is shown
# once per session (until the guest dismisses it) and the footer is added to every FAQ / generated answer. There is
# deliberately no setting that turns them off: they go away only when the content itself has been verified and this
# code is changed in review.
SAMPLE_BANNER = (
    "ℹ️ **Sample data.** This chatbot is a demonstration. The menu, prices, opening hours and every answer I give about "
    "the restaurant are illustrative samples that the restaurant has not verified. Please confirm anything important "
    "with the restaurant directly."
)
SAMPLE_FOOTER = (
    "🔖 *Sample data: this answer comes from illustrative sample documents that the restaurant has not verified. "
    "Please confirm important details with the restaurant.*"
)


def with_sample_footer(text):
    return f"{text}\n\n{SAMPLE_FOOTER}"


CAPABILITIES = (
    "🍛 **Explore the menu**: *\"veg starters under ₹250\"*, *\"Jain options\"*, *\"kuch teekha\"*\n"
    "🪑 **Book, change or cancel a table**: *\"table for 4 kal raat 8 baje\"*, *\"cancel my booking\"*\n"
    "❓ **Ask about the restaurant**: opening hours, booking rules, the menu (other details are not in my verified records)"
)


def smalltalk_reply(text):
    t = text.lower()
    if re.search(r"\b(?:thanks|thank|thx|dhanyavaad|shukriya|cheers|appreciate)\b", t):
        return "You're most welcome! 🙏 Is there anything else I can help you with?"
    if re.search(r"\b(?:bye|goodbye|see you|see ya|good night|take care|later)\b", t):
        return "Dhanyavaad! We look forward to seeing you at The Daily Dish. 🙏"
    if re.search(r"\b(?:who are you|what can you do|what do you do|help|assist|"
                 r"your name|call you|are you a bot|real person|human|yourself|"
                 r"who made you|what can i ask)\b", t):
        return (
            "I'm the Daily Dish assistant, a chatbot for our restaurant. 🤖\n\n"
            "Here's what I can help with:\n\n" + CAPABILITIES
        )
    return "Namaste! 🙏 Welcome to The Daily Dish. How can I help you today?\n\n" + CAPABILITIES


def complaint_reply():
    return (
        "I'm really sorry about your experience. That's not the standard we want to "
        "offer, and your feedback matters to us. 🙏\n\n"
        f"Please {CALL_MANAGER} and mention what happened, "
        "so we can make it right as soon as possible."
    )


def out_of_scope_reply():
    return (
        "Sorry, I can only help with things related to The Daily Dish. 🙏\n\n"
        + CAPABILITIES
    )


def clarify_reply():
    return (
        "I'm not quite sure what you need. Could you tell me which of these you'd like?\n\n"
        + CAPABILITIES
    )


def canned_reply(intent, text=""):
    if intent == "smalltalk":
        return smalltalk_reply(text)
    if intent == "complaint":
        return complaint_reply()
    if intent == "out_of_scope":
        return out_of_scope_reply()
    return clarify_reply()
