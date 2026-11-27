"""
Menu search for The Daily Dish.

Pure Python (no Streamlit), so it can be unit-tested on its own.

How a menu question is answered
-------------------------------
1. ROUTE   : is this a menu question or an FAQ question?   (is_menu_query)
2. PARSE   : pull hard constraints out of the text          (parse_filters)
             "vegan dishes under $15" -> {diet: vegan, max_price: 15}
3. FILTER  : drop every dish that breaks a constraint       (filter_menu)
4. RANK    : order the survivors by meaning (embeddings)    (search_menu)

Why filter first and rank second?
Embeddings are great at fuzzy ideas ("something light and refreshing")
but unreliable for hard rules ("under $15", "vegan"). A dish that is 40%
vegan makes no sense, so hard rules are enforced with plain code and
embeddings only decide the ORDER of what is left.
"""

import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. LOAD
# ------------------------------------------------------------

def load_menu(path="menu.csv"):
    """Read menu.csv into a DataFrame with clean types."""
    df = pd.read_csv(path)
    df["price"] = df["price"].astype(float)
    df["gluten_free"] = df["gluten_free"].str.lower().eq("yes")
    return df.reset_index(drop=True)


def menu_item_text(row):
    """The text we embed for one dish (what the model 'reads')."""
    return (
        f"{row['name']}. {row['category']}. {row['description']}. "
        f"{row['diet']}. {row['spice']} spice."
    )


def _normalize(vectors):
    """Scale every vector to length 1 so a dot product = cosine similarity."""
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-9, None)


def build_menu_embeddings(model, df):
    texts = [menu_item_text(row) for _, row in df.iterrows()]
    return _normalize(model.encode(texts))


# ------------------------------------------------------------
# 2. PARSE FILTERS (rule-based, regex)
# ------------------------------------------------------------

# Words that map to a menu category in menu.csv
CATEGORY_WORDS = {
    "Starters": ["starter", "starters", "appetizer", "appetizers", "appetiser", "appetisers"],
    "Salads": ["salad", "salads"],
    "Flatbreads": ["flatbread", "flatbreads", "pizza", "pizzas"],
    "Mains": ["main", "mains", "entree", "entrees", "main course"],
    "Desserts": ["dessert", "desserts", "sweet", "sweets"],
    "Drinks": ["drink", "drinks", "beverage", "beverages"],
    "Kids": ["kid", "kids", "child", "children"],
}

# "under $15", "below 20", "less than $12.50", "cheaper than 18"
_PRICE_STRONG = re.compile(
    r"(?:under|below|less than|cheaper than)\s*\$?\s*(\d+(?:\.\d+)?)"
)
# "up to $15", "within $15", "max $15" -> need a $ sign, otherwise
# "up to 12 guests" would be mistaken for a price.
_PRICE_WEAK = re.compile(
    r"(?:up to|within|max(?:imum)?)\s*\$\s*(\d+(?:\.\d+)?)"
)
# "$15 or less"
_PRICE_OR_LESS = re.compile(
    r"\$\s*(\d+(?:\.\d+)?)\s*(?:or less|or under|or below)"
)

_NON_VEG = re.compile(r"\bnon[- ]?veg(?:etarian)?\b")
_VEGETARIAN = re.compile(r"\b(?:vegetarian|veggie|veg)\b")
_VEGAN = re.compile(r"\bvegan\b")

_MILD = re.compile(r"\b(?:not spicy|non[- ]spicy|not too spicy|mild|no spice)\b")
_SPICY = re.compile(r"\b(?:spicy|spice|hot|fiery|chili|chilli)\b")

_GLUTEN = re.compile(r"\bgluten\b")

# Phrases that mean "I want a dish recommendation" even with no filter
_RECOMMEND = re.compile(
    r"\b(?:recommend|recommendation|suggest|suggestion|something|show me|"
    r"in the mood|craving|what should i (?:eat|order|get|have))\b"
)


def parse_filters(query):
    """
    Extract hard constraints from a free-text query.

    Returns a dict. Missing constraints are None / False, e.g.
    {'max_price': 15.0, 'diet': 'vegan', 'spice': None,
     'gluten_free': False, 'category': None}
    """
    q = query.lower()

    # --- price ---
    max_price = None
    for pattern in (_PRICE_STRONG, _PRICE_WEAK, _PRICE_OR_LESS):
        match = pattern.search(q)
        if match:
            max_price = float(match.group(1))
            break

    # --- diet (order matters: "non-vegetarian" contains "vegetarian") ---
    diet = None
    if _NON_VEG.search(q):
        diet = "non-vegetarian"
    elif _VEGETARIAN.search(q):
        diet = "vegetarian"  # vegan dishes are vegetarian too
    elif _VEGAN.search(q):
        diet = "vegan"

    # --- spice (check "not spicy" before "spicy") ---
    spice = None
    if _MILD.search(q):
        spice = "mild"
    elif _SPICY.search(q):
        spice = "spicy"

    # --- gluten-free ---
    gluten_free = bool(_GLUTEN.search(q))

    # --- category ---
    category = None
    for cat, words in CATEGORY_WORDS.items():
        if re.search(r"\b(?:" + "|".join(words) + r")\b", q):
            category = cat
            break

    return {
        "max_price": max_price,
        "diet": diet,
        "spice": spice,
        "gluten_free": gluten_free,
        "category": category,
    }


def has_filters(filters):
    return any(
        [
            filters["max_price"] is not None,
            filters["diet"],
            filters["spice"],
            filters["gluten_free"],
            filters["category"],
        ]
    )


# ------------------------------------------------------------
# ROUTER: menu question or FAQ question?
# ------------------------------------------------------------

def is_menu_query(query, filters=None):
    """
    Very simple rule-based intent router.

    Menu question if the user asks for a recommendation OR mentions any
    hard constraint (diet, price, spice, gluten, category).
    Everything else ("what are your hours?") goes to the FAQ.

    A trained intent classifier (Level 3) would replace this.
    """
    if filters is None:
        filters = parse_filters(query)
    return bool(_RECOMMEND.search(query.lower())) or has_filters(filters)


# ------------------------------------------------------------
# 3. FILTER
# ------------------------------------------------------------

def filter_menu(df, filters):
    """Keep only dishes that satisfy every constraint."""
    mask = pd.Series(True, index=df.index)

    if filters["max_price"] is not None:
        mask &= df["price"] <= filters["max_price"]

    if filters["diet"] == "vegan":
        mask &= df["diet"] == "vegan"
    elif filters["diet"] == "vegetarian":
        mask &= df["diet"].isin(["vegetarian", "vegan"])
    elif filters["diet"] == "non-vegetarian":
        mask &= df["diet"] == "non-vegetarian"

    if filters["spice"] == "spicy":
        mask &= df["spice"].isin(["medium", "hot"])
    elif filters["spice"] == "mild":
        mask &= df["spice"] == "mild"

    if filters["gluten_free"]:
        mask &= df["gluten_free"]

    if filters["category"]:
        mask &= df["category"] == filters["category"]

    return df[mask]


# ------------------------------------------------------------
# 4. RANK (semantic search among the survivors)
# ------------------------------------------------------------

def search_menu(model, df, embeddings, query, filters, top_k=3):
    """
    Return up to `top_k` dishes as a list of dicts (best first),
    each with an extra 'score' (cosine similarity to the query).
    Also returns how many dishes passed the filters.
    """
    candidates = filter_menu(df, filters)
    if candidates.empty:
        return [], 0

    query_vec = _normalize(model.encode([query]))[0]

    # embeddings are unit length -> dot product == cosine similarity
    scores = embeddings[candidates.index.to_numpy()] @ query_vec
    best = np.argsort(-scores)[:top_k]

    results = []
    for pos in best:
        item = candidates.iloc[pos].to_dict()
        item["score"] = float(scores[pos])
        results.append(item)

    return results, len(candidates)


# ------------------------------------------------------------
# DISPLAY HELPERS
# ------------------------------------------------------------

def describe_filters(filters):
    """Human-readable list, e.g. ['vegan', 'under $15']."""
    parts = []
    if filters["diet"]:
        parts.append(filters["diet"])
    if filters["spice"]:
        parts.append(filters["spice"] if filters["spice"] == "mild" else "spicy")
    if filters["gluten_free"]:
        parts.append("gluten-free")
    if filters["category"]:
        parts.append(filters["category"].lower())
    if filters["max_price"] is not None:
        parts.append(f"under ${filters['max_price']:g}")
    return parts


def format_results(results):
    """Markdown list of dishes."""
    lines = []
    for item in results:
        tags = [item["diet"]]
        if item["spice"] != "mild":
            tags.append(f"{item['spice']} spice")
        if item["gluten_free"]:
            tags.append("gluten-free")
        lines.append(
            f"- **{item['name']}** — ${item['price']:.2f}  \n"
            f"  _{', '.join(tags)}_ · {item['description']}"
        )
    return "\n".join(lines)
