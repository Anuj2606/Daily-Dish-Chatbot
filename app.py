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
4. Thumbs up/down feedback  -> saved to the database (feedback table) for later analysis
"""

import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from sqlalchemy.exc import SQLAlchemyError

from answer_verifier import Candidate, decide_with_verdict, make_verifier
from booking_management import (
    ManageState,
    current_prompt as manage_prompt,
    handle_manage_message as manage_handle,
    is_manage_query,
)
from canned_replies import CALL_US, SAMPLE_BANNER, canned_reply, with_sample_footer
from faq_loader import clean_text, load_faq_pairs, split_question_answer
from faq_retrieval import (
    FAQ_CLARIFY_K,
    FAQ_MIN_COSINE,
    FAQ_MIN_MARGIN,
    build_faq_retriever,
    faq_decision,
    load_aliases,
)
from intent_classifier import IntentClassifier
from llm_providers import get_llm_provider
from rag_answer import RagAnswerer, build_rag_index
from routing import FAQ_OVERRIDE_COSINE, ROUTE_OF_LABEL, decide_route
import allergy
import notifications
from storage import get_store
from menu_search import (
    build_menu_embeddings,
    describe_filters,
    find_named_dishes,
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
    now_ist,
)

FAQ_PDF_PATH = "The-Daily-Dish-FAQ.pdf"
MENU_FILE = "menu.csv"
FAQ_ALIASES_FILE = "data/faq_aliases.csv"   # extra (mostly Hinglish) phrasings per FAQ
KNOWLEDGE_DIR = "knowledge"                   # RAG documents (see knowledge_base.py)
KB_ALIASES_FILE = "data/kb_aliases.csv"       # Hinglish phrasings per document chunk
INTENT_MODEL_FILE = "models/intent_clf.joblib"
# FAQ answers need cosine similarity >= FAQ_MIN_COSINE (see faq_retrieval.py
# for how it was chosen and measured); otherwise "I don't know".
MENU_MIN_SCORE = 0.25     # cosine below this (no filters) = "no good match"
MENU_TOP_K = 3            # dishes shown for open-ended requests
MENU_TOP_K_FILTERED = 5   # dishes shown when the user gave hard filters

SUGGESTED_QUESTIONS = [
    "What are your opening hours?",
    "How far ahead can I book a table?",
    "Book a table for 4 kal raat 8 baje",
    "Show me veg starters under ₹250",
    "Recommend something spicy",
    "Any Jain options?",
]

st.set_page_config(
    page_title="Daily Dish AI Chatbot",
    page_icon="🍽️",
    layout="centered",
)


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
    faq_pairs = load_faq_pairs(FAQ_PDF_PATH)

    # Fail with a clear message instead of a confusing numpy error
    if not faq_pairs:
        raise ValueError(
            "No FAQ pairs found. Check the PDF format "
            "(expected '1. Q: ... A: ...')."
        )

    # The SAME builder the evaluation harness measures: question+answer text plus
    # Hinglish/paraphrase aliases per FAQ, cosine similarity, FAISS inner-product index.
    retriever = build_faq_retriever(load_model(), faq_pairs, load_aliases(FAQ_ALIASES_FILE))
    return faq_pairs, retriever


@st.cache_resource
def load_intent_model():
    """Trained intent classifier. None if the file is missing/incompatible
    (the app then falls back to the old keyword rules)."""
    try:
        return IntentClassifier.load(INTENT_MODEL_FILE)
    except Exception as error:
        print(f"[intent model unavailable, using keyword rules] {error}")
        return None


@st.cache_resource
def build_menu():
    """Load menu.csv and embed every dish (cached like the FAQ index)."""
    menu_df = load_menu(MENU_FILE)
    return menu_df, build_menu_embeddings(load_model(), menu_df)


model = load_model()
faq_pairs, faq_retriever = build_knowledge_base()
menu_df, menu_embeddings = build_menu()
intent_model = load_intent_model()

# Optional LLM answer verification: OFF unless DAILY_DISH_VERIFY=1 and ANTHROPIC_API_KEY are set.
# It is built each run (cheap; no network) so tests and deployments can switch it without a cache.
# NOT YET EVALUATED: see scripts/eval_verifier.py. When on, the customer's question and the top FAQ
# entries are sent to the Claude API.
verifier = make_verifier()
VERIFY_FLOOR = FAQ_MIN_COSINE   # questions whose best score is below this never reach the verifier


# Optional retrieval-augmented answers (RAG): OFF unless DAILY_DISH_RAG=1 and GEMINI_API_KEY are set.
# The question (phone numbers / e-mails removed) and the retrieved restaurant text are sent to the Gemini API.
# Every generated answer is validated (cited passages, numbers must appear in them) and falls back to the
# plain passage on any problem. See rag_answer.py and the README. NOT YET EVALUATED for faithfulness (phase 5).
@st.cache_resource
def build_rag_knowledge():
    return build_rag_index(load_model(), faq_pairs, load_aliases(FAQ_ALIASES_FILE), KNOWLEDGE_DIR, KB_ALIASES_FILE)


rag = None
_rag_provider = get_llm_provider()
if _rag_provider is not None:
    try:
        _rag_chunks, _rag_retriever = build_rag_knowledge()
        rag = RagAnswerer(_rag_retriever, _rag_chunks, _rag_provider)
    except Exception as error:   # noqa: BLE001 - RAG is optional: the plain bot keeps working
        print(f"[RAG unavailable, using the plain FAQ bot] {type(error).__name__}: {error}")


# ============================================================
# AGENT 1 — QUERY UNDERSTANDING (now also an intent router)
# ============================================================
# Decides what the message is about (booking, menu, FAQ, complaint, small talk...)
# A booking is a multi-turn conversation, so while one is in progress
# every message goes to the reservation assistant first.

if "reservation" not in st.session_state:
    st.session_state.reservation = ReservationState()
# cancelling / changing an existing booking is its own small conversation
if "manage" not in st.session_state:
    st.session_state.manage = ManageState()


def _is_other_question(text):
    """Used mid-booking: is this message about something other than the booking?"""
    if intent_model:
        prediction = intent_model.predict(text)
        return prediction.accepted and prediction.label != "booking"
    return "?" in text or is_menu_query(text)


def rule_based_route(user_query, filters):
    """Old keyword router: only used if the trained model is unavailable."""
    if is_reservation_query(user_query):
        return "reservation"
    return "menu" if is_menu_query(user_query, filters) else "faq"


def query_understanding_agent(user_query):
    """
    Decides what the message is about.

    1. A booking in progress always wins (it is a multi-turn conversation).
    2. Otherwise the TRAINED CLASSIFIER predicts the intent. If it is not
       confident enough (below its threshold) we ask the user to clarify.
    2b. Retrieval override: if the classifier says "dead end" (complaint /
       small talk / out-of-scope / unsure) but the FAQ search matches very
       confidently, trust the FAQ search (see routing.py).
    3. No model file -> the old keyword rules (degraded mode).
    """
    cleaned_query = clean_text(user_query)
    filters = parse_filters(user_query)  # original text: keeps "₹250"

    # 0. ALLERGY SAFETY FIRST (allergy.py). A deterministic detector that runs before everything else, including an
    #    open booking: an allergy message must never be absorbed as a booking "special request" (it is not stored) and
    #    must never reach the menu recommender, which answers "what should I avoid" with "you might enjoy".
    allergy_hit = allergy.detect_allergy(user_query)
    if allergy_hit.triggered:
        open_conversation = (
            "reservation" if st.session_state.reservation.stage != "idle"
            else "manage" if st.session_state.manage.stage != "idle" else None
        )
        return {
            "original_query": user_query,
            "cleaned_query": cleaned_query,
            "keywords": cleaned_query.split(),
            "intent": "allergy",
            "intent_label": "allergy / dietary safety (rule-based)",
            "fallback_intent": "faq",
            "filters": filters,
            "allergy": allergy_hit,
            "resume": open_conversation,   # the usual "your booking is still open" reminder is added after the reply
        }

    booking_active = st.session_state.reservation.stage != "idle"
    # "cancel my booking" must NOT reach the classifier: it would read it as a NEW booking.
    # A high-precision rule routes it (and an open cancel/change conversation) first.
    manage_active = st.session_state.manage.stage != "idle" or is_manage_query(user_query)

    prediction = intent_model.predict(user_query) if intent_model else None
    faq_score = faq_retriever.search(cleaned_query, 1)[0].score

    # where to go if a message in the middle of a booking is a side question:
    # the most likely intent that is NOT "booking"
    if prediction:
        others = {k: v for k, v in prediction.probabilities.items() if k != "booking"}
        fallback_intent = ROUTE_OF_LABEL[max(others, key=others.get)]
    else:
        fallback_intent = "menu" if is_menu_query(user_query, filters) else "faq"

    if booking_active:
        intent, intent_label = "reservation", "booking in progress"
    elif manage_active:
        intent, intent_label = "manage", "cancel / change booking"
    elif prediction is None:
        intent = rule_based_route(user_query, filters)
        intent_label = f"{intent} (keyword rules)"
    else:
        decision = decide_route(prediction, faq_score, FAQ_OVERRIDE_COSINE)
        intent = decision.route
        if decision.reason == "faq-override":
            intent_label = f"faq (override: classifier said {decision.label}, FAQ match {faq_score:.0%})"
        elif decision.reason == "unsure":
            intent_label = f"unsure ({prediction.label} {prediction.confidence:.0%})"
        else:
            intent_label = f"{prediction.label} ({prediction.confidence:.0%})"

    return {
        "original_query": user_query,
        "cleaned_query": cleaned_query,
        "keywords": cleaned_query.split(),
        "intent": intent,
        "intent_label": intent_label,
        "fallback_intent": fallback_intent,
        "filters": filters,
        "allergy": allergy_hit,   # not triggered, but may still earn a safety note (see the main workflow)
    }


# ============================================================
# AGENT 2 — DOCUMENT RETRIEVAL (FAQ search or menu search)
# ============================================================

def menu_retrieval(processed_query):
    filters = processed_query["filters"]
    top_k = MENU_TOP_K_FILTERED if has_filters(filters) else MENU_TOP_K

    named = find_named_dishes(menu_df, processed_query["original_query"])

    if named and not has_filters(filters):
        # "price of butter chicken": show exactly that dish
        return {"type": "menu", "results": named, "n_matching": len(named),
                "filters": filters, "named": True}

    results, n_matching = search_menu(
        model,
        menu_df,
        menu_embeddings,
        processed_query["original_query"],
        filters,
        top_k=top_k,
    )
    if named:  # named dish(es) first, then whatever the filters found
        names = {d["name"] for d in named}
        results = (named + [r for r in results if r["name"] not in names])[:MENU_TOP_K_FILTERED]
    return {
        "type": "menu",
        "results": results,
        "n_matching": n_matching,
        "filters": filters,
        "named": bool(named),
    }


def _bookings_unavailable(error):
    """The database is down: say so plainly. The FAQ, menu and everything else keep working."""
    print(f"[database unavailable] {type(error).__name__}: {str(error)[:200]}")
    st.session_state.reservation.reset()
    st.session_state.manage.reset()
    return (f"Sorry, bookings are temporarily unavailable on my side. 🙏 Please try again in a few minutes, "
            f"or {CALL_US} and we'll help right away.")


def _send_notifications():
    """Hand due SMS/WhatsApp messages to the provider in the background (a no-op when notifications are off)."""
    provider = notifications.get_provider()
    if provider is not None:
        try:
            notifications.kick_async(get_store(), provider)
        except SQLAlchemyError as error:
            print(f"[notifications not dispatched] {type(error).__name__}")


def retrieval_agent(processed_query):
    if processed_query["intent"] == "allergy":
        # Deterministic, template-based and checked by allergy.reply_is_acceptable: no model, no recommendation.
        return {
            "type": "allergy",
            "text": allergy.build_reply(processed_query["allergy"], booking_open=bool(processed_query.get("resume"))),
        }

    if processed_query["intent"] == "manage":
        try:
            reply = manage_handle(
                st.session_state.manage,
                processed_query["original_query"],
                defer_check=_is_other_question,
            )
        except SQLAlchemyError as error:
            reply = _bookings_unavailable(error)
        if reply is not None:
            _send_notifications()
            return {"type": "reservation", "text": reply}
        processed_query["intent"] = processed_query["fallback_intent"]
        processed_query["resume"] = "manage"

    if processed_query["intent"] == "reservation":
        try:
            reply = reservation_handle(
                st.session_state.reservation,
                processed_query["original_query"],
                defer_check=_is_other_question,
            )
        except SQLAlchemyError as error:
            reply = _bookings_unavailable(error)
        if reply is not None:
            _send_notifications()
            return {"type": "reservation", "text": reply}
        # Not about the booking (e.g. "do you have parking?"): answer it
        # normally, then remind the user their booking is still open.
        processed_query["intent"] = processed_query["fallback_intent"]
        processed_query["resume"] = "reservation"

    if processed_query["intent"] == "complaint":
        try:   # keep the message so the manager can read it later; never let logging break the reply
            get_store().add_complaint(now_ist(), processed_query["original_query"])
        except SQLAlchemyError as error:
            print(f"[complaint not saved] {type(error).__name__}")

    if rag is not None and processed_query["intent"] in ("faq", "out_of_scope"):
        generated = rag.answer(processed_query["original_query"])
        # "gated": nothing in our documents is close, so the normal paths handle it.
        # "refused" on an out-of-scope message: the usual out-of-scope reply is better than "call us".
        if generated.status in ("answered", "fallback") or (generated.status == "refused" and processed_query["intent"] == "faq"):
            return {"type": "rag", "result": generated}

    if processed_query["intent"] in ("complaint", "smalltalk", "out_of_scope", "clarify"):
        return {
            "type": "canned",
            "text": canned_reply(processed_query["intent"], processed_query["original_query"]),
        }

    if processed_query["intent"] == "menu":
        return menu_retrieval(processed_query)

    hits = faq_retriever.search(processed_query["cleaned_query"], FAQ_CLARIFY_K)
    hit = hits[0]
    # answer / clarify / refuse from retrieval alone: the same function the evaluation measures
    action = faq_decision(hits, FAQ_MIN_COSINE, FAQ_MIN_MARGIN)
    verified = False

    if verifier is not None and hit.score >= VERIFY_FLOOR:
        # Let Claude read the question and the top FAQs and pick the one that actually answers it
        # (or none). If the check fails for any reason the retrieval-only decision stands.
        candidates = [Candidate(*split_question_answer(faq_pairs[h.index])) for h in hits[:FAQ_CLARIFY_K]]
        verdict = verifier.verify(processed_query["original_query"], candidates)
        action, chosen = decide_with_verdict(hits, verdict, action)
        if verdict.available:
            verified = True
            if chosen is not None:   # the verifier may prefer a different FAQ than retrieval's top hit
                hit = next(h for h in hits if h.index == chosen)

    return {
        "type": "faq",
        "answer": faq_pairs[hit.index],
        "score": hit.score,  # cosine similarity: 1.0 = same meaning
        "confidence": max(0.0, min(1.0, hit.score)),
        "faq_number": hit.index + 1,
        "hits": hits,
        "action": action,
        "verified": verified,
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
            "Try different filters, e.g. *veg starters under ₹250*."
        ),
        "confidence": None,
        "source": None,
    }

    if not results:
        return not_found

    top_score = results[0]["score"]

    # With no hard filters we only have the semantic score to trust.
    if not filtered and not retrieved_data.get("named") and top_score < MENU_MIN_SCORE:
        return not_found

    if retrieved_data.get("named"):
        header = "Here's what I found:"
        confidence = None
        source = "Menu — matched by dish name"
    elif filtered:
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

    if retrieved_data["type"] == "canned":
        return {"text": retrieved_data["text"], "confidence": None, "source": None}

    if retrieved_data["type"] == "allergy":
        # Always the sample wording: nothing in the code can mark these records as verified (see allergy.py).
        source = "Allergen records (illustrative SAMPLE data, not verified by the restaurant); always confirm with staff"
        return {"text": retrieved_data["text"], "confidence": None, "source": source}

    if retrieved_data["type"] == "rag":
        generated = retrieved_data["result"]
        labels = "; ".join(c.label for c in generated.citations)
        if generated.status == "answered":
            source = f"Sources: {labels} (AI answer written from these passages)"
        elif generated.status == "fallback":
            source = f"Source: {labels} (shown as written)"
        else:
            source = None
        if generated.status in ("answered", "fallback"):
            return {"text": with_sample_footer(generated.text), "confidence": None, "source": source}
        return {"text": generated.text, "confidence": None, "source": source}

    if retrieved_data["type"] == "menu":
        return menu_response(retrieved_data)

    if retrieved_data["action"] == "clarify":
        # The best match is not clearly better than the runner-up: ask instead of guessing.
        options = [
            {"index": h.index, "question": split_question_answer(faq_pairs[h.index])[0]}
            for h in retrieved_data["hits"][:FAQ_CLARIFY_K]
        ]
        return {
            "text": "I want to be sure I give you the right answer. Did you mean one of these?",
            "confidence": None,
            "source": None,
            "options": options,
        }

    if retrieved_data["action"] == "refuse":
        return {
            "text": (
                "Sorry, I couldn't find relevant information "
                "related to your question."
            ),
            "confidence": None,
            "source": None,
        }

    question, answer = split_question_answer(retrieved_data["answer"])

    checked = " (checked by Claude)" if retrieved_data.get("verified") else ""
    return {
        "text": with_sample_footer(answer),
        # the cosine score says little once the FAQ has been read and confirmed
        "confidence": None if retrieved_data.get("verified") else retrieved_data["confidence"],
        "source": f"FAQ #{retrieved_data['faq_number']}: {question}{checked}".strip(": "),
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
        "intent": response.get("intent"),
        "options": response.get("options"),   # "did you mean ...?" buttons, until one is chosen
        # what the feedback log receives if the guest rates this answer: never the words of an allergy question
        "question": allergy.PLACEHOLDER_QUESTION if response.get("private") else user_query,
    })


def choose_faq_option(msg_index, faq_index):
    """The user tapped one of the "did you mean ...?" options: answer it directly."""
    st.session_state.messages[msg_index]["options"] = None
    question, answer = split_question_answer(faq_pairs[faq_index])
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({
        "role": "assistant",
        "content": with_sample_footer(answer),
        "confidence": None,
        "source": f"FAQ #{faq_index + 1}: {question}",
        "intent": "faq (chosen from options)",
        "options": None,
        "question": question,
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
    try:
        get_store().add_feedback(
            now_ist(), msg.get("question", ""), msg["content"], msg.get("confidence"),
            "thumbs_up" if value == 1 else "thumbs_down",
        )
    except SQLAlchemyError as error:   # logging feedback must never break the chat
        print(f"[feedback not saved] {type(error).__name__}")


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🍽️ The Daily Dish AI Chatbot")
st.write(
    "Namaste! 🙏 Ask about our menu, book a table, or ask about opening hours, "
    "booking rules and Jain / vegan options."
)

# ============================================================
# UPGRADE 3 — SUGGESTED QUESTION BUTTONS
# ============================================================
# WHY: Many users don't know what to ask. Buttons remove the
# "blank page" problem and show what the bot is good at.
# A clicked button simply becomes the user's query.

if not st.session_state.get("sample_banner_dismissed"):
    st.info(SAMPLE_BANNER)
    if st.button("Got it", key="sample_banner_ok"):
        st.session_state.sample_banner_dismissed = True
        st.rerun()

clicked_question = None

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
    # an unanswered "did you mean ...?" prompt expires once the user asks something new
    for earlier in st.session_state.messages:
        earlier["options"] = None
    processed = query_understanding_agent(user_query)
    retrieved = retrieval_agent(processed)
    response = response_generation_agent(retrieved)
    if retrieved["type"] in ("menu", "faq", "rag"):
        # Defence in depth: the question touched an allergen word or asked for gluten-free food but was NOT handled as
        # an allergy question. Never leave a bare dish list or FAQ answer standing; add the safety note.
        note = allergy.safety_note(processed["allergy"])
        if note:
            response["text"] += "\n\n" + note
    elif retrieved["type"] == "canned" and processed["intent"] in ("complaint", "out_of_scope", "clarify"):
        # R7: a one-word message such as "prawns?" or "peanuts?" lands on the generic clarify reply, and a message that
        # names an allergen can be routed as a complaint or out-of-scope. The canned reply is kept as it is; the safety
        # note is added only when an allergen was actually mentioned (or gluten-free food was asked for). Smalltalk
        # (greetings, thanks) is left alone, as are booking replies, which never reach this branch.
        note = allergy.safety_note(processed["allergy"])
        if note:
            response["text"] += "\n\n" + note
    response["private"] = processed["intent"] == "allergy"   # health information: never written to the feedback log
    if processed.get("resume") == "manage":
        response["text"] += (
            "\n\n---\n📌 *Your booking change is still open.* " + manage_prompt(st.session_state.manage)
        )
    elif processed.get("resume"):
        response["text"] += (
            "\n\n---\n📌 *Your table booking is still in progress.* "
            + current_prompt(st.session_state.reservation)
        )
    response["intent"] = processed["intent_label"]
    memory_agent(user_query, response)

# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            if message.get("source") or message.get("intent"):
                lines = []
                if message.get("intent"):
                    lines.append(f"🧭 Intent: {message['intent']}")
                if message.get("confidence") is not None:
                    lines.append(f"🎯 Match confidence: {message['confidence']:.0%}")
                if message.get("source"):
                    lines.append(f"📄 Source — {message['source']}")
                st.caption("  \n".join(lines))
            if message.get("options"):
                for option in message["options"]:
                    st.button(
                        option["question"],
                        key=f"option_{i}_{option['index']}",
                        on_click=choose_faq_option,
                        args=(i, option["index"]),
                        use_container_width=True,
                    )
            else:
                st.feedback(
                    "thumbs",
                    key=f"feedback_{i}",
                    on_change=save_feedback,
                    args=(i,),
                )
