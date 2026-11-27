# ============================================================
# THE DAILY DISH — MULTI-AGENT RAG CHATBOT
# ============================================================

"""
PROJECT OVERVIEW
----------------
FAQ chatbot using semantic search (embeddings + FAISS).

AGENT 1 - Query Understanding : cleans the query + routes (booking / menu / FAQ)
AGENT 2 - Document Retrieval  : finds the closest FAQ with FAISS
AGENT 3 - Memory              : stores the conversation + metadata
AGENT 4 - Response Generation : formats the answer / handles low confidence

LEVEL 1 UPGRADES (this version)
-------------------------------
1. Caching                  -> model + FAISS index are built only once
2. Confidence + source      -> every answer shows a match score and its FAQ
3. Suggested question buttons -> one-click common questions
4. Thumbs up/down feedback  -> saved to feedback_log.csv for later analysis
"""

import csv
import os
import re
from datetime import datetime

import faiss
import numpy as np
import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

from menu_search import (
    build_menu_embeddings,
    describe_filters,
    format_results,
    has_filters,
    is_menu_query,
    load_menu,
    parse_filters,
    search_menu,
)
from reservation import (
    ReservationState,
    current_prompt,
    handle_message as reservation_handle,
    is_reservation_query,
)

FAQ_PDF_PATH = "The-Daily-Dish-FAQ.pdf"
MENU_FILE = "menu.csv"
FEEDBACK_FILE = "feedback_log.csv"
DISTANCE_THRESHOLD = 0.9  # L2 distance above this = "I don't know"
MENU_MIN_SCORE = 0.25     # cosine below this (no filters) = "no good match"
MENU_TOP_K = 3            # dishes shown for open-ended requests
MENU_TOP_K_FILTERED = 5   # dishes shown when the user gave hard filters

SUGGESTED_QUESTIONS = [
    "What are your opening hours?",
    "Do you offer home delivery?",
    "Book a table for 4 tomorrow at 8 pm",
    "Show me vegan dishes under $15",
    "Recommend something spicy",
    "Any gluten-free desserts?",
]

st.set_page_config(
    page_title="Daily Dish AI Chatbot",
    page_icon="🍽️",
    layout="centered",
)


# ============================================================
# TEXT HELPERS
# ============================================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text


def split_question_answer(faq_text):
    """Split one FAQ chunk like '3. q ... a: ...' into (question, answer)."""
    match = re.search(r"\d+\.\s*(q.*?)\s*a:\s*(.*)", faq_text, re.DOTALL)
    if match:
        question = re.sub(r"\s+", " ", match.group(1)).strip()
        question = re.sub(r"^q[:.]?\s*", "", question).capitalize()
        answer = re.sub(r"\s+", " ", match.group(2)).strip()
        return question, answer
    return "", re.sub(r"\s+", " ", faq_text).strip()


# ============================================================
# UPGRADE 1 — CACHING
# ============================================================
# WHY: Streamlit re-runs this whole file on EVERY click/message.
# Without caching we would reload the model, re-read the PDF and
# re-embed all FAQs each time (slow!). @st.cache_resource runs the
# function once, keeps the result in memory, and reuses it.

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def build_knowledge_base():
    """Read PDF -> split into FAQ pairs -> embed -> build FAISS index."""
    reader = PdfReader(FAQ_PDF_PATH)

    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    cleaned = clean_text(full_text)

    pattern = r"(\d+\.\s*q.*?a:.*?)(?=\d+\.\s*q|$)"
    faq_pairs = [m.strip() for m in re.findall(pattern, cleaned, re.DOTALL)]

    # Fail with a clear message instead of a confusing numpy error
    if not faq_pairs:
        raise ValueError(
            "No FAQ pairs found. Check the PDF format "
            "(expected '1. Q ... A: ...')."
        )

    model = load_model()
    embeddings = np.array(model.encode(faq_pairs)).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return faq_pairs, embeddings, index


@st.cache_resource
def build_menu():
    """Load menu.csv and embed every dish (cached like the FAQ index)."""
    menu_df = load_menu(MENU_FILE)
    return menu_df, build_menu_embeddings(load_model(), menu_df)


model = load_model()
faq_pairs, faq_embeddings, index = build_knowledge_base()
menu_df, menu_embeddings = build_menu()


# ============================================================
# AGENT 1 — QUERY UNDERSTANDING (now also an intent router)
# ============================================================
# Decides what the message is about: a TABLE BOOKING, the MENU or the FAQ.
# A booking is a multi-turn conversation, so while one is in progress
# every message goes to the reservation assistant first.

if "reservation" not in st.session_state:
    st.session_state.reservation = ReservationState()


def _is_other_question(text):
    """Used mid-booking: is the user asking something unrelated?"""
    return "?" in text or is_menu_query(text)


def query_understanding_agent(user_query):
    cleaned_query = clean_text(user_query)
    filters = parse_filters(user_query)  # original text: keeps "$15"
    fallback_intent = "menu" if is_menu_query(user_query, filters) else "faq"

    booking_active = (
        st.session_state.reservation.stage != "idle"
        or is_reservation_query(user_query)
    )
    return {
        "original_query": user_query,
        "cleaned_query": cleaned_query,
        "keywords": cleaned_query.split(),
        "intent": "reservation" if booking_active else fallback_intent,
        "fallback_intent": fallback_intent,
        "filters": filters,
    }


# ============================================================
# AGENT 2 — DOCUMENT RETRIEVAL (FAQ search or menu search)
# ============================================================

def menu_retrieval(processed_query):
    filters = processed_query["filters"]
    top_k = MENU_TOP_K_FILTERED if has_filters(filters) else MENU_TOP_K

    results, n_matching = search_menu(
        model,
        menu_df,
        menu_embeddings,
        processed_query["original_query"],
        filters,
        top_k=top_k,
    )
    return {
        "type": "menu",
        "results": results,
        "n_matching": n_matching,
        "filters": filters,
    }


def retrieval_agent(processed_query):
    if processed_query["intent"] == "reservation":
        reply = reservation_handle(
            st.session_state.reservation,
            processed_query["original_query"],
            defer_check=_is_other_question,
        )
        if reply is not None:
            return {"type": "reservation", "text": reply}
        # Not about the booking (e.g. "do you have parking?"): answer it
        # normally, then remind the user their booking is still open.
        processed_query["intent"] = processed_query["fallback_intent"]
        processed_query["resume"] = True

    if processed_query["intent"] == "menu":
        return menu_retrieval(processed_query)

    query_embedding = np.array(
        model.encode([processed_query["cleaned_query"]])
    ).astype("float32")

    distances, indices = index.search(query_embedding, 1)
    best_idx = int(indices[0][0])
    best_distance = float(distances[0][0])

    # UPGRADE 2 — CONFIDENCE
    # WHY: L2 distance is hard for humans to read. Cosine similarity
    # measures the ANGLE between two vectors (1.0 = same meaning,
    # 0 = unrelated), so we turn it into a 0-100% "match score".
    q = query_embedding[0]
    d = faq_embeddings[best_idx]
    cosine = float(np.dot(q, d) / (np.linalg.norm(q) * np.linalg.norm(d)))
    confidence = max(0.0, min(1.0, cosine))

    return {
        "type": "faq",
        "answer": faq_pairs[best_idx],
        "distance": best_distance,
        "confidence": confidence,
        "faq_number": best_idx + 1,
    }


# ============================================================
# AGENT 4 — RESPONSE GENERATION
# ============================================================

def menu_response(retrieved_data):
    results = retrieved_data["results"]
    filters = retrieved_data["filters"]
    filtered = has_filters(filters)
    not_found = {
        "text": (
            "Sorry, I couldn't find a dish matching that. "
            "Try different filters, e.g. *vegan dishes under $15*."
        ),
        "confidence": None,
        "source": None,
    }

    if not results:
        return not_found

    top_score = results[0]["score"]

    # With no hard filters we only have the semantic score to trust.
    if not filtered and top_score < MENU_MIN_SCORE:
        return not_found

    if filtered:
        header = f"Here's what I found ({', '.join(describe_filters(filters))}):"
        # Match % is meaningless when filters did the work, so hide it.
        confidence = None
        source = (
            f"Menu — {retrieved_data['n_matching']} dish(es) matched "
            f"({', '.join(describe_filters(filters))})"
        )
    else:
        header = "You might enjoy:"
        confidence = max(0.0, min(1.0, top_score))
        source = "Menu — semantic match"

    return {
        "text": f"{header}\n\n{format_results(results)}",
        "confidence": confidence,
        "source": source,
    }


def response_generation_agent(retrieved_data):
    """Returns a dict: text + (confidence, source) when an answer is found."""
    if retrieved_data["type"] == "reservation":
        return {
            "text": retrieved_data["text"],
            "confidence": None,
            "source": "Booking assistant",
        }

    if retrieved_data["type"] == "menu":
        return menu_response(retrieved_data)

    if retrieved_data["distance"] > DISTANCE_THRESHOLD:
        return {
            "text": (
                "Sorry, I couldn't find relevant information "
                "related to your question."
            ),
            "confidence": None,
            "source": None,
        }

    question, answer = split_question_answer(retrieved_data["answer"])

    return {
        "text": answer.capitalize(),
        "confidence": retrieved_data["confidence"],
        "source": f"FAQ #{retrieved_data['faq_number']}: {question}".strip(": "),
    }


# ============================================================
# AGENT 3 — MEMORY
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


def memory_agent(user_query, response):
    # Store the extra info too (confidence/source) so the chat history
    # can re-draw it on every Streamlit re-run.
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.session_state.messages.append({
        "role": "assistant",
        "content": response["text"],
        "confidence": response["confidence"],
        "source": response["source"],
        "question": user_query,
    })


# ============================================================
# UPGRADE 4 — FEEDBACK LOGGING
# ============================================================
# WHY: Feedback is DATA. Later you can see which questions get 👎,
# add missing FAQs, or tune the threshold. Real ML systems improve
# from this kind of signal.

def save_feedback(msg_index):
    value = st.session_state.get(f"feedback_{msg_index}")
    if value is None:
        return

    msg = st.session_state.messages[msg_index]
    is_new_file = not os.path.exists(FEEDBACK_FILE)

    with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new_file:
            writer.writerow(
                ["timestamp", "question", "answer", "confidence", "feedback"]
            )
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            msg.get("question", ""),
            msg["content"],
            "" if msg.get("confidence") is None else round(msg["confidence"], 3),
            "thumbs_up" if value == 1 else "thumbs_down",
        ])


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🍽️ The Daily Dish AI Chatbot")
st.write(
    "Welcome! Ask about reservations, delivery, menu, timings, "
    "events and restaurant information."
)

# ============================================================
# UPGRADE 3 — SUGGESTED QUESTION BUTTONS
# ============================================================
# WHY: Many users don't know what to ask. Buttons remove the
# "blank page" problem and show what the bot is good at.
# A clicked button simply becomes the user's query.

clicked_question = None

if not st.session_state.messages:
    st.caption("Try one of these:")
    cols = st.columns(2)
    for i, question in enumerate(SUGGESTED_QUESTIONS):
        if cols[i % 2].button(question, key=f"suggest_{i}", use_container_width=True):
            clicked_question = question

typed_question = st.chat_input("Ask your question here...")
user_query = typed_question or clicked_question

# ============================================================
# MAIN WORKFLOW
# ============================================================
# We process the new message BEFORE drawing the history, so the
# answer (and its feedback buttons) appear in the same run.

if user_query:
    processed = query_understanding_agent(user_query)
    retrieved = retrieval_agent(processed)
    response = response_generation_agent(retrieved)
    if processed.get("resume"):
        response["text"] += (
            "\n\n---\n📌 *Your table booking is still in progress.* "
            + current_prompt(st.session_state.reservation)
        )
    memory_agent(user_query, response)

# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            if message.get("source"):
                lines = []
                if message.get("confidence") is not None:
                    lines.append(f"🎯 Match confidence: {message['confidence']:.0%}")
                lines.append(f"📄 Source — {message['source']}")
                st.caption("  \n".join(lines))
            st.feedback(
                "thumbs",
                key=f"feedback_{i}",
                on_change=save_feedback,
                args=(i,),
            )
