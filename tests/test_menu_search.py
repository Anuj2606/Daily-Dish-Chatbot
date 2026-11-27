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
    filter_menu,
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


# ---------- parse_filters ----------

@pytest.mark.parametrize(
    "query, field, expected",
    [
        ("vegan dishes under $15", "diet", "vegan"),
        ("vegan dishes under $15", "max_price", 15.0),
        ("anything below 12.50", "max_price", 12.5),
        ("something for $20 or less", "max_price", 20.0),
        ("up to $18 please", "max_price", 18.0),
        ("Do you have vegetarian or vegan options?", "diet", "vegetarian"),
        ("non-vegetarian mains", "diet", "non-vegetarian"),
        ("I want something spicy", "spice", "spicy"),
        ("not too spicy please", "spice", "mild"),
        ("gluten free desserts", "gluten_free", True),
        ("gluten free desserts", "category", "Desserts"),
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
        "Show me vegan dishes under $15",
        "Recommend something light",
        "any gluten-free options?",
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
    ],
)
def test_faq_queries(query):
    assert not is_menu_query(query)


# ---------- filtering ----------

def test_vegan_filter_only_returns_vegan(menu):
    out = filter_menu(menu, parse_filters("vegan"))
    assert len(out) > 0 and set(out["diet"]) == {"vegan"}


def test_vegetarian_includes_vegan(menu):
    out = filter_menu(menu, parse_filters("vegetarian"))
    assert {"vegetarian", "vegan"} <= set(out["diet"])
    assert "non-vegetarian" not in set(out["diet"])


def test_price_filter(menu):
    out = filter_menu(menu, parse_filters("under $10"))
    assert len(out) > 0 and (out["price"] <= 10).all()


def test_combined_filters(menu):
    out = filter_menu(menu, parse_filters("gluten-free vegan desserts"))
    assert len(out) > 0
    assert set(out["category"]) == {"Desserts"}
    assert set(out["diet"]) == {"vegan"}
    assert out["gluten_free"].all()


def test_impossible_filters_return_nothing(menu):
    assert filter_menu(menu, parse_filters("vegan mains under $5")).empty


# ---------- ranking ----------

def test_search_respects_filters_and_ranks(menu):
    model = FakeModel()
    emb = build_menu_embeddings(model, menu)
    filters = parse_filters("vegan under $16")

    results, n = search_menu(model, menu, emb, "vegan under $16", filters, top_k=3)

    assert n >= len(results) > 0
    assert all(r["diet"] == "vegan" and r["price"] <= 16 for r in results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_finds_named_dish(menu):
    model = FakeModel()
    emb = build_menu_embeddings(model, menu)
    query = "salmon risotto"

    results, _ = search_menu(model, menu, emb, query, parse_filters(query), top_k=1)

    assert "Salmon" in results[0]["name"]
