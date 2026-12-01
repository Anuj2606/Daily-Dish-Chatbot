"""Allergy safety: detector, matrix, replies and guards. No model, no network, no Streamlit."""

import ast
import csv
import glob
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import allergy  # noqa: E402
from allergy import AllergenMatrix, detect_allergy  # noqa: E402
from canned_replies import RESTAURANT_PHONE  # noqa: E402
from faq_loader import load_faq_pairs  # noqa: E402
from scripts import eval_allergy  # noqa: E402

DEV_ROWS = eval_allergy.load(ROOT / "data" / "allergy_dev.csv")
BY_EXPECT = {k: [r for r in DEV_ROWS if r["expect"] == k] for k in ("trigger", "pref", "none")}


# ============================================================
# the development set, message by message
# ============================================================

@pytest.mark.parametrize("row", BY_EXPECT["trigger"], ids=lambda r: r["id"])
def test_allergy_messages_trigger_the_handler(row):
    d = detect_allergy(row["text"])
    assert d.triggered, f"missed: {row['text']!r}"
    assert set(row["allergens"]) <= set(d.allergens), f"{row['text']!r}: found {d.allergens}"


@pytest.mark.parametrize("row", BY_EXPECT["pref"], ids=lambda r: r["id"])
def test_plain_gluten_free_preference_is_not_an_allergy_trigger(row):
    d = detect_allergy(row["text"])
    assert not d.triggered and d.gluten_preference, row["text"]


@pytest.mark.parametrize("row", BY_EXPECT["none"], ids=lambda r: r["id"])
def test_ordinary_messages_are_left_alone(row):
    d = detect_allergy(row["text"])
    assert not d.triggered and not d.gluten_preference, f"false positive: {row['text']!r} -> {d}"


def test_dev_set_has_the_mix_it_claims():
    assert len(BY_EXPECT["trigger"]) >= 100 and len(BY_EXPECT["none"]) >= 50
    languages = {r["language"] for r in DEV_ROWS}
    assert {"en", "hinglish", "devanagari", "typo"} <= languages
    assert len({r["text"] for r in DEV_ROWS}) == len(DEV_ROWS)          # no duplicated message


# ============================================================
# targeted behaviour
# ============================================================

def test_normalize():
    assert allergy.normalize("  I'm ALLERGIC   to Peanuts!!! ") == "im allergic to peanuts"
    assert allergy.normalize("nut-free / dairy_free") == "nut free dairy free"
    assert allergy.normalize("nutsss") == "nutss"
    assert allergy.normalize("café") == "cafe"
    assert allergy.normalize("काजू") == "काजू"                          # Devanagari signs survive
    assert allergy.normalize(None) == ""


@pytest.mark.parametrize("text, allergens", [
    ("I am allergic to cashews", ("tree_nuts",)),
    ("allergic to prawns and fish", ("fish", "shellfish")),
    ("allergic to seafood", ("fish", "shellfish")),
    ("I have celiac disease", ("gluten",)),
    ("allergic to nuts, dairy and eggs", ("tree_nuts", "dairy", "egg")),
    ("kaju aur moongphali se allergy", ("tree_nuts", "peanuts")),
])
def test_allergens_found(text, allergens):
    assert detect_allergy(text).allergens == allergens


def test_dish_names_are_not_allergen_mentions():
    """'Kerala Prawn Curry' is a dish, not a shellfish request: no trigger, no allergen note."""
    for text in ("how much is the kerala prawn curry", "is the goan fish curry spicy", "tell me about the pistachio kulfi",
                 "amritsari fish fry price", "do you have butter chicken"):
        d = detect_allergy(text)
        assert not d.triggered and not d.allergen_mentioned, text


def test_dish_with_allergy_cue_keeps_the_dish_for_the_answer():
    d = detect_allergy("I'm allergic, can I eat the kerala prawn curry?")
    assert d.triggered and d.dishes == ("Kerala Prawn Curry",) and d.allergens == ()
    d = detect_allergy("is the butter chicken safe for someone with a nut allergy")
    assert d.allergens == ("tree_nuts",) and "Butter Chicken" in d.dishes


def test_weak_ingredient_words_need_an_allergy_cue():
    for text in ("naan without butter please", "I don't like paneer", "chicken tikka with extra yogurt", "I love cheese naan"):
        assert not detect_allergy(text).triggered, text
    assert detect_allergy("I'm allergic to butter").allergens == ("dairy",)
    assert detect_allergy("my child has a ghee allergy").triggered


def test_gluten_preference_versus_medical_gluten():
    assert detect_allergy("any gluten free options").gluten_preference
    for text in ("I have celiac disease, any gluten free options?", "gluten allergy, what can I eat", "gluten free for my coeliac friend",
                 "is there any gluten in the naan", "doctor said no gluten"):
        d = detect_allergy(text)
        assert d.triggered and not d.gluten_preference, text


def test_emergency_words_set_the_emergency_flag():
    assert detect_allergy("my son is having a reaction").emergency
    assert detect_allergy("can't breathe after eating nuts").emergency
    assert not detect_allergy("I have a nut allergy").emergency


def test_hinglish_flag():
    assert detect_allergy("mujhe kaju se allergy hai").hinglish
    assert detect_allergy("मुझे काजू से एलर्जी है").hinglish
    assert not detect_allergy("I am allergic to cashews").hinglish


def test_the_detector_never_raises_on_odd_input():
    for text in (None, "", " ", "\n\t", "😀" * 50, "a" * 5000, "allergy " * 500, "<script>alert(1)</script>", "'; DROP TABLE bookings; --"):
        detect_allergy(text)


def test_fuzzy_matching_does_not_fire_on_ordinary_words():
    """Typo tolerance must not turn 'what' into 'wheat' or 'mild' into 'milk': scan every long word in our own texts."""
    texts = [open(f, encoding="utf-8").read() for f in glob.glob(str(ROOT / "knowledge" / "*.md"))] + load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))
    with open(ROOT / "menu.csv", newline="", encoding="utf-8") as f:
        texts += [r["description"] + " " + r["name"] for r in csv.DictReader(f)]
    words = {w for t in texts for w in re.findall(r"[a-z]{6,}", allergy.normalize(t))}
    exact = [p for p, *_ in allergy._compiled_aliases()]
    collisions = [(w, allergy._fuzzy_hits(w, [])[0][4]) for w in sorted(words)
                  if allergy._fuzzy_hits(w, []) and not any(p.fullmatch(w) for p in exact)]
    assert collisions == []
    for short in ("what", "wheel", "mild", "milky", "nutty", "trout", "regg", "mustang", "sesamoid"):
        assert not detect_allergy(f"do you have {short}").allergen_mentioned, short


def test_speed():
    import time
    start = time.perf_counter()
    for row in DEV_ROWS:
        detect_allergy(row["text"])
    assert (time.perf_counter() - start) / len(DEV_ROWS) < 0.005          # milliseconds per message, run on every message


# ============================================================
# the allergen matrix
# ============================================================

def test_matrix_rejects_any_free_or_safe_status():
    for bad in ("free", "safe", "none", "no", "unknown", ""):
        with pytest.raises(ValueError):
            AllergenMatrix([{"dish": "Dal Tadka", "allergen": "tree_nuts", "status": bad}])
    with pytest.raises(ValueError):
        AllergenMatrix([{"dish": "Dal Tadka", "allergen": "unobtainium", "status": "contains"}])


def test_missing_information_is_unknown_never_free():
    matrix = allergy.default_matrix()
    for dish in allergy.dish_names():
        for allergen in allergy.ALLERGEN_ORDER:
            assert matrix.status(dish, allergen) in ("contains", "may_contain", "unknown")
    assert matrix.status("Dal Tadka", "tree_nuts") == "unknown"
    assert matrix.status("Totally Made Up Dish", "dairy") == "unknown"
    assert matrix.status("malai kofta", "tree_nuts") == "contains"            # lookup is case-insensitive


def test_the_documents_nut_free_suggestion_is_deliberately_not_encoded():
    """knowledge/allergens_and_diets.md says to 'ask for nut-free options such as Dal Tadka, Chana Masala or Aloo Gobi'.
    We never make a free-from claim, so those stay unknown."""
    matrix = allergy.default_matrix()
    for dish in ("Dal Tadka", "Chana Masala", "Aloo Gobi"):
        assert matrix.status(dish, "tree_nuts") == "unknown"


def test_every_matrix_row_is_backed_by_evidence_in_its_source():
    with open(allergy.MATRIX_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    menu = {r["name"]: r["description"] for r in csv.DictReader(open(ROOT / "menu.csv", newline="", encoding="utf-8"))}
    squash = lambda t: re.sub(r"\s+", " ", t).lower()   # noqa: E731
    assert len(rows) >= 30
    for row in rows:
        assert row["dish"] in menu, row
        assert row["status"] in allergy.STATUSES and row["allergen"] in allergy.ALLERGENS
        source = menu[row["dish"]] if row["source"] == "menu.csv" else (ROOT / row["source"]).read_text(encoding="utf-8")
        assert squash(row["evidence"]) in squash(source), f"evidence not found in {row['source']}: {row}"


def test_matrix_is_marked_unverified_everywhere():
    with open(allergy.MATRIX_PATH, newline="", encoding="utf-8") as f:
        assert {r["verified"] for r in csv.DictReader(f)} == {"no"}
    assert allergy.MATRIX_VERIFIED is False


def test_dishes_with_lists_follow_the_menu_order():
    nuts = allergy.default_matrix().dishes_with("tree_nuts")
    assert nuts["contains"] == ["Paneer Butter Masala", "Jain Paneer Lababdar", "Malai Kofta", "Pistachio Kulfi"]
    assert nuts["may_contain"] == ["Gajar Ka Halwa"]
    assert allergy.default_matrix().dishes_with("egg") == {"contains": [], "may_contain": []}


# ============================================================
# replies
# ============================================================

def reply(text, **kw):
    return allergy.build_reply(detect_allergy(text), **kw)


def test_every_reply_confirms_with_staff_and_has_the_phone_number():
    for row in BY_EXPECT["trigger"]:
        assert RESTAURANT_PHONE in reply(row["text"]), row["text"]


def test_no_reply_recommends_or_claims_safety():
    forbidden = re.compile(r"you might enjoy|here's what i found|recommend|suitable|perfect for|\bsafe\b|surakshit", re.I)
    for row in BY_EXPECT["trigger"]:
        text = allergy._strip_allowed(reply(row["text"]))
        assert not forbidden.search(text), f"{row['text']!r} -> {forbidden.search(text).group(0)}"


def test_the_evaluation_script_finds_no_unsafe_reply():
    results = eval_allergy.run(DEV_ROWS)
    assert eval_allergy.reply_checks(results) == []


def test_reply_for_a_dish_states_only_what_the_matrix_says():
    contains = reply("does the malai kofta contain nuts")
    assert "Malai Kofta** contains nuts" in contains and "Please avoid it" in contains
    maybe = reply("is the gajar ka halwa ok, I'm allergic to nuts")
    assert "may contain nuts" in maybe
    unknown = reply("is the dal tadka ok for a nut allergy")
    assert "do not have confirmed information" in unknown and "Our records say" not in unknown and "Please avoid it" not in unknown
    facts = reply("I'm allergic, can I eat the kerala prawn curry?")
    assert "contains shellfish" in facts and "I cannot confirm" not in facts.split("Our records")[0]


def test_reply_for_an_allergen_lists_documented_dishes_and_denies_safety_of_the_rest():
    text = reply("I am allergic to cashews. Which dishes should I avoid?")
    for dish in ("Malai Kofta", "Paneer Butter Masala", "Jain Paneer Lababdar", "Pistachio Kulfi"):
        assert dish in text
    assert "may be incomplete" in text and "I cannot confirm that any dish is free of nuts" in text
    nodata = reply("my son is allergic to peanuts")
    assert "no dish-level records" in nodata and "Malai Kofta" not in nodata


def test_unspecified_allergy_asks_which_ingredient_and_names_no_dish():
    text = reply("i have an allergy")
    assert "which ingredient" in text and not any(d in text for d in allergy.dish_names())


def test_emergency_line_comes_first_and_only_when_needed():
    urgent = reply("my son is having an allergic reaction")
    assert "112" in urgent and urgent.index("112") < urgent.index("Our kitchen")
    assert "112" not in reply("I have a nut allergy")


def test_hinglish_guests_get_hinglish_and_english_guests_get_english():
    assert "shukriya" in reply("mujhe kaju se allergy hai") and "shukriya" not in reply("I am allergic to cashews")
    assert "Paneer Butter Masala, Jain Paneer Lababdar, Malai Kofta aur Pistachio Kulfi" in reply("mujhe kaju se allergy hai")


def test_open_booking_adds_the_not_saved_line():
    assert "not saved this in your booking" in reply("I have a nut allergy", booking_open=True)
    assert "booking" not in reply("I have a nut allergy", booking_open=False).lower().replace("allergy before you order", "")


def test_the_guard_rejects_unsafe_text_and_a_failing_reply_is_replaced():
    assert allergy.reply_is_acceptable(f"Please confirm with staff on {RESTAURANT_PHONE}.")
    assert not allergy.reply_is_acceptable("Please confirm with staff.")                              # no phone
    for unsafe in ("You might enjoy Dal Tadka.", "Dal Tadka is safe for you.", "Try our nut-free options.",
                   "These dishes are free of nuts.", "I recommend the aloo gobi.", "Dal Tadka is suitable."):
        assert not allergy.reply_is_acceptable(f"{unsafe} Call {RESTAURANT_PHONE}."), unsafe
    # a matrix that somehow produced a recommendation would be replaced by the fixed fallback
    assert allergy.reply_is_acceptable(allergy.fallback_reply("en")) and allergy.reply_is_acceptable(allergy.fallback_reply("hi"))


# ============================================================
# defence in depth: notes on answers that did not come through the handler
# ============================================================

def test_safety_notes():
    assert "cross-contact" in allergy.safety_note(detect_allergy("any gluten free options"))
    assert "allergy" in allergy.safety_note(detect_allergy("show me prawn starters"))
    for neutral in ("veg starters under 250", "any jain options", "what time do you close", "butter chicken price"):
        assert allergy.safety_note(detect_allergy(neutral)) == "", neutral
    assert allergy.safety_note(detect_allergy("I am allergic to nuts")) == ""            # handled elsewhere, never double-answered
    assert RESTAURANT_PHONE in allergy.safety_note(detect_allergy("any gluten free options"))
    assert "kitchen" in allergy.safety_note(detect_allergy("kuch gluten free milega kya"))


# ============================================================
# privacy: this module must not be able to store anything
# ============================================================

def test_allergy_module_has_no_persistence_or_logging():
    tree = ast.parse((ROOT / "allergy.py").read_text(encoding="utf-8"))
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"storage", "sqlalchemy", "logging", "sqlite3", "requests", "urllib", "notifications", "llm_providers"}
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"] == []   # nothing printed either


# ============================================================
# the evaluation script and the independent holdout
# ============================================================

def test_evaluation_script_passes_on_the_dev_set(monkeypatch, tmp_path):
    results = eval_allergy.run(DEV_ROWS)
    text, summary = eval_allergy.report("x", results)
    assert summary["hit"] == summary["n_trig"] and summary["fp"] == 0 and summary["bad_replies"] == 0
    lo, hi = eval_allergy.wilson(summary["hit"], summary["n_trig"])
    assert 0.95 < lo < hi <= 1.0


def test_wilson_interval():
    lo, hi = eval_allergy.wilson(30, 30)
    assert hi == 1.0 and 0.88 < lo < 0.9
    assert eval_allergy.wilson(0, 0)[0] != eval_allergy.wilson(0, 0)[0]                  # nan


HOLDOUT = ROOT / "data" / "allergy_holdout.csv"


@pytest.mark.skipif(not HOLDOUT.exists(), reason="the independent holdout (data/allergy_holdout.csv) has not been supplied yet")
def test_holdout_is_well_formed_and_separate_from_the_dev_set():
    """Format and separation only. The holdout's accuracy is REPORTED by scripts/eval_allergy.py --holdout and never tuned on."""
    rows = eval_allergy.load(HOLDOUT)
    assert len(rows) >= 30
    assert {r["expect"] for r in rows} <= {"trigger", "pref", "none"}
    assert {allergy.normalize(r["text"]) for r in rows}.isdisjoint({allergy.normalize(r["text"]) for r in DEV_ROWS})
    assert len({r["id"] for r in rows}) == len(rows)
