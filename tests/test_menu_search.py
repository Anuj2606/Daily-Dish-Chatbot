"""Unit tests for menu_search (no Streamlit, no model download needed)."""

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from menu_search import (  # noqa: E402
    build_menu_embeddings,
    describe_filters,
    filter_menu,
    format_results,
    is_menu_query,
    load_menu,
    parse_filters,
    search_menu,
)

MENU_PATH = Path(__file__).resolve().parent.parent / "menu.csv"


class FakeModel:
    """Word-hashing stand-in for SentenceTransformer: same API, no download."""

    def encode(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(256)
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
            out.append(vec)
        return np.array(out)


@pytest.fixture(scope="module")
def menu():
    return load_menu(MENU_PATH)


# ---------- menu data sanity ----------

def test_menu_data_is_clean(menu):
    assert len(menu) >= 40
    assert menu["name"].is_unique
    assert (menu["price"] > 0).all()
    assert set(menu["diet"]) <= {"vegetarian", "vegan", "non-vegetarian"}
    assert set(menu["spice"]) <= {"mild", "medium", "hot"}
    assert menu["description"].str.len().min() > 10


def test_menu_matches_faq_claims(menu):
    names = set(menu["name"])
    # dishes named as "most popular" in the FAQ
    assert {"Butter Chicken", "Dal Makhani", "Hyderabadi Chicken Dum Biryani"} <= names
    # FAQ says a Jain Thali exists and there is a kids' menu
    assert "Jain Thali" in names
    assert "Kids" in set(menu["category"])
    # FAQ says more than half the menu is vegetarian
    assert (menu["diet"] != "non-vegetarian").mean() > 0.5


# ---------- parse_filters ----------

@pytest.mark.parametrize(
    "query, field, expected",
    [
        ("vegan dishes under ₹300", "diet", "vegan"),
        ("vegan dishes under ₹300", "max_price", 300.0),
        ("anything below 250", "max_price", 250.0),
        ("below Rs. 250", "max_price", 250.0),
        ("less than rs 400", "max_price", 400.0),
        ("under INR 350", "max_price", 350.0),
        ("within 400 rupees", "max_price", 400.0),
        ("up to ₹300 please", "max_price", 300.0),
        ("₹300 or less", "max_price", 300.0),
        ("paneer 250 se kam", "max_price", 250.0),   # Hinglish
        ("300 tak kuch batao", "max_price", 300.0),  # Hinglish
        ("Do you have vegetarian or vegan options?", "diet", "vegetarian"),
        ("veg starters", "diet", "vegetarian"),
        ("shakahari khana", "diet", "vegetarian"),
        ("non-veg mains", "diet", "non-vegetarian"),
        ("maansahari", "diet", "non-vegetarian"),
        ("I want something spicy", "spice", "spicy"),
        ("kuch teekha chahiye", "spice", "spicy"),
        ("not too spicy please", "spice", "mild"),
        ("kam teekha", "spice", "mild"),
        ("gluten free desserts", "gluten_free", True),
        ("gluten free desserts", "category", "Desserts"),
        ("any jain options?", "jain", True),
        ("no onion no garlic", "jain", True),
        ("chicken biryani", "category", "Rice"),
        ("which naan do you have", "category", "Breads"),
        ("kuch meetha", "category", "Desserts"),
        ("do you have a kids' menu?", "category", "Kids"),
    ],
)
def test_parse_filters(query, field, expected):
    assert parse_filters(query)[field] == expected


def test_party_size_is_not_a_price():
    assert parse_filters("can you seat up to 12 guests?")["max_price"] is None


# ---------- router ----------

@pytest.mark.parametrize(
    "query",
    [
        "Show me veg starters under ₹250",
        "Recommend something light",
        "any gluten-free options?",
        "any Jain options?",
        "kuch teekha batao",
        "do you have a kids menu",
    ],
)
def test_menu_queries(query):
    assert is_menu_query(query)


@pytest.mark.parametrize(
    "query",
    [
        "What are your opening hours?",
        "Do you have parking available?",
        "What is your most popular dish?",
        "Can I bring my own cake?",
        "Do you offer takeout or delivery?",
        "Do you accept UPI?",
        "Are prices inclusive of GST?",
    ],
)
def test_faq_queries(query):
    assert not is_menu_query(query)


# ---------- filtering ----------

def test_vegan_filter_only_returns_vegan(menu):
    out = filter_menu(menu, parse_filters("vegan"))
    assert len(out) > 0 and set(out["diet"]) == {"vegan"}


def test_vegetarian_includes_vegan(menu):
    out = filter_menu(menu, parse_filters("veg"))
    assert {"vegetarian", "vegan"} <= set(out["diet"])
    assert "non-vegetarian" not in set(out["diet"])


def test_price_filter(menu):
    out = filter_menu(menu, parse_filters("under ₹150"))
    assert len(out) > 0 and (out["price"] <= 150).all()


def test_jain_filter(menu):
    out = filter_menu(menu, parse_filters("jain"))
    assert len(out) > 0 and out["jain"].all()
    assert "Jain Thali" in set(out["name"])
    assert "non-vegetarian" not in set(out["diet"])


def test_spicy_filter_excludes_mild(menu):
    out = filter_menu(menu, parse_filters("spicy"))
    assert len(out) > 0 and "mild" not in set(out["spice"])


def test_combined_filters(menu):
    out = filter_menu(menu, parse_filters("gluten-free vegan desserts"))
    assert len(out) > 0
    assert set(out["category"]) == {"Desserts"}
    assert set(out["diet"]) == {"vegan"}
    assert out["gluten_free"].all()


def test_impossible_filters_return_nothing(menu):
    assert filter_menu(menu, parse_filters("vegan mains under ₹50")).empty


# ---------- ranking ----------

def test_search_respects_filters_and_ranks(menu):
    model = FakeModel()
    emb = build_menu_embeddings(model, menu)
    query = "vegan under ₹250"

    results, n = search_menu(model, menu, emb, query, parse_filters(query), top_k=3)

    assert n >= len(results) > 0
    assert all(r["diet"] == "vegan" and r["price"] <= 250 for r in results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_finds_named_dish(menu):
    model = FakeModel()
    emb = build_menu_embeddings(model, menu)
    query = "hyderabadi chicken dum"

    results, _ = search_menu(model, menu, emb, query, parse_filters(query), top_k=1)

    assert results[0]["name"] == "Hyderabadi Chicken Dum Biryani"


# ---------- display ----------

def test_display_uses_rupees_and_veg_labels(menu):
    filters = parse_filters("jain thali under ₹500")
    assert describe_filters(filters) == ["Jain", "thalis", "under ₹500"]

    model = FakeModel()
    results, _ = search_menu(
        model, menu, build_menu_embeddings(model, menu), "jain thali", filters
    )
    text = format_results(results)
    assert "₹400" in text and "$" not in text
    assert "Veg" in text and "Jain" in text
