"""
Fixed replies for intents that need no retrieval:
smalltalk, complaint, out_of_scope, and "clarify" (the model is unsure).

Pure functions, so they can be tested without Streamlit.
"""

import re

# Sample number: keep it in sync with the FAQ (tests/test_canned_replies.py checks).
RESTAURANT_PHONE = "+91 20 1234 5678"

CAPABILITIES = (
    "🍛 **Explore the menu**: *\"veg starters under ₹250\"*, *\"Jain options\"*, *\"kuch teekha\"*\n"
    "🪑 **Book, change or cancel a table**: *\"table for 4 kal raat 8 baje\"*, *\"cancel my booking\"*\n"
    "❓ **Ask about the restaurant**: timings, parking, delivery, payments, events"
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
        f"Please call our manager on **{RESTAURANT_PHONE}** and mention what happened, "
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
