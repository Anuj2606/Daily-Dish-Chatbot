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
from canned_replies import RETIRED_PLACEHOLDER_PHONE  # noqa: E402
from faq_loader import load_faq_pairs, split_question_answer  # noqa: E402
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
    assert not hasattr(allergy, "MATRIX_VERIFIED")        # no switch exists that could mark sample data as verified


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


def test_every_reply_sends_the_guest_to_restaurant_staff_and_contains_no_phone_number():
    for row in BY_EXPECT["trigger"]:
        text = reply(row["text"])
        assert any(line in text for line in allergy.STAFF_LINES), row["text"]
        assert RETIRED_PLACEHOLDER_PHONE not in text and not allergy._PHONE_LIKE.search(text), row["text"]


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
    assert "do not have confirmed information" in unknown and "illustrative sample records" not in unknown and "Please avoid it" not in unknown
    facts = reply("I'm allergic, can I eat the kerala prawn curry?")
    assert "contains shellfish" in facts and "I cannot confirm" not in facts          # no allergen was named, so no free-of line


def test_reply_for_an_allergen_lists_documented_dishes_and_denies_safety_of_the_rest():
    text = reply("I am allergic to cashews. Which dishes should I avoid?")
    for dish in ("Malai Kofta", "Paneer Butter Masala", "Jain Paneer Lababdar", "Pistachio Kulfi"):
        assert dish in text
    assert "may be incomplete or wrong" in text and "I cannot confirm that any dish is free of nuts" in text
    nodata = reply("my son is allergic to peanuts")
    assert "no dish-level information" in nodata and "Malai Kofta" not in nodata


def test_unspecified_allergy_asks_which_ingredient_and_names_no_dish():
    text = reply("i have an allergy")
    assert "which ingredient" in text and not any(d in text for d in allergy.dish_names())


def test_emergency_line_comes_first_and_only_when_needed():
    urgent = reply("my son is having an allergic reaction")
    assert "112" in urgent and urgent.index("112") < urgent.index("Cross-contact")
    assert "112" not in reply("I have a nut allergy")


def test_hinglish_guests_get_hinglish_and_english_guests_get_english():
    assert "shukriya" in reply("mujhe kaju se allergy hai") and "shukriya" not in reply("I am allergic to cashews")
    assert "Paneer Butter Masala, Jain Paneer Lababdar, Malai Kofta aur Pistachio Kulfi" in reply("mujhe kaju se allergy hai")


def test_open_booking_adds_the_not_saved_line():
    assert "not saved this in your booking" in reply("I have a nut allergy", booking_open=True)
    assert "booking" not in reply("I have a nut allergy", booking_open=False).lower().replace("allergy before you order", "")


def test_the_guard_rejects_unsafe_text_and_a_failing_reply_is_replaced():
    assert allergy.reply_is_acceptable(allergy.STAFF_LINES[0])
    assert allergy.reply_is_acceptable(allergy.STAFF_LINES[1])
    assert not allergy.reply_is_acceptable("Please confirm with staff.")                              # not the required staff line
    assert not allergy.reply_is_acceptable(f"{allergy.STAFF_LINES[0]} Call {RETIRED_PLACEHOLDER_PHONE}.")      # a phone number is never allowed
    assert not allergy.reply_is_acceptable(f"{allergy.STAFF_LINES[0]} Call 020 1234 5678.")
    for unsafe in ("You might enjoy Dal Tadka.", "Dal Tadka is safe for you.", "Try our nut-free options.",
                   "These dishes are free of nuts.", "I recommend the aloo gobi.", "Dal Tadka is suitable."):
        assert not allergy.reply_is_acceptable(f"{unsafe} {allergy.STAFF_LINES[0]}"), unsafe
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
    note = allergy.safety_note(detect_allergy("any gluten free options"))
    assert "restaurant staff" in note and RETIRED_PLACEHOLDER_PHONE not in note and not allergy._PHONE_LIKE.search(note)
    assert "kitchen" in allergy.safety_note(detect_allergy("kuch gluten free milega kya"))


# ============================================================
# privacy: this module must not be able to store anything
# ============================================================

def test_allergy_module_has_no_persistence_or_logging():
    tree = ast.parse((ROOT / "allergy.py").read_text(encoding="utf-8"))
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"storage", "sqlalchemy", "logging", "sqlite3", "requests", "urllib", "notifications", "llm_providers",
                           "canned_replies"}          # canned_replies is where the placeholder phone number lives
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


# ============================================================
# Phase 1 corrections: unverified claims, phone number, sample wording
# ============================================================

ALL_REPLIES = None


def every_allergy_text():
    """Every distinct text an allergy answer can show: all replies (with and without an open booking), both notes, both languages."""
    texts = set()
    for row in BY_EXPECT["trigger"]:
        d = detect_allergy(row["text"])
        for booking_open in (False, True):
            texts.add(allergy.build_reply(d, booking_open=booking_open))
    for lang in ("en", "hi"):
        texts |= {allergy.fallback_reply(lang), allergy._t(lang)["gluten_note"], allergy._t(lang)["allergen_note"]}
    texts |= {t for template in (allergy._EN, allergy._HI) for t in template.values()}
    return texts


def test_no_phone_number_anywhere_in_any_allergy_text():
    for text in every_allergy_text():
        assert RETIRED_PLACEHOLDER_PHONE not in text and "1234 5678" not in text and not allergy._PHONE_LIKE.search(text), text[:80]


def test_retired_claims_never_appear_in_any_allergy_text():
    """The kitchen-practice claims we removed (they were not verified) must not come back in a template or a reply."""
    for text in every_allergy_text():
        found = allergy.RETIRED_CLAIMS.search(text)
        assert not found, f"retired claim {found.group(0)!r} in: {text[:100]}"
    for retired in ("Our kitchen handles nuts, dairy, gluten and shellfish", "so the kitchen can advise you", "The tandoor and the bread station are shared",
                    "prepared in a separate pan", "separate section of the kitchen with separate utensils", "naturally gluten-free",
                    "nut-free options such as Dal Tadka", "can be prepared without butter", "Your health matters more than anything",
                    "describes the recipe only", "clean pans on request", "dedicated fryer"):
        assert allergy.RETIRED_CLAIMS.search(retired), f"the guard no longer recognises: {retired}"
        assert not allergy.reply_is_acceptable(f"{retired}. {allergy.STAFF_LINES[0]}"), retired


def test_every_sentence_reporting_a_record_carries_the_unverified_qualifier():
    for row in BY_EXPECT["trigger"]:
        d = detect_allergy(row["text"])
        text = allergy.build_reply(d)
        reports_records = any(k in text for k in ("contain it:", "contains ", "may contain", " hota hai", "ho sakta hai")) and "I do not have confirmed" not in text
        if reports_records and (d.allergens or d.dishes) and (d.dishes or any(allergy.default_matrix().dishes_with(a)["contains"] for a in d.allergens)):
            qualifier = "illustrative sample records, which have not yet been verified by the restaurant"
            qualifier_hi = "illustrative sample records ke hisaab se, jinhe restaurant ne abhi verify nahi kiya hai"
            assert qualifier in text or qualifier_hi in text, (row["text"], text[:200])


def test_the_sample_wording_cannot_be_switched_off(monkeypatch):
    """No flag, however it is set, changes what the replies say about their own reliability."""
    before = {row["id"]: reply(row["text"]) for row in BY_EXPECT["trigger"]}
    monkeypatch.setattr(allergy, "MATRIX_VERIFIED", True, raising=False)
    monkeypatch.setattr(allergy, "VERIFIED", True, raising=False)
    after = {row["id"]: reply(row["text"]) for row in BY_EXPECT["trigger"]}
    assert before == after
    assert "not yet been verified by the restaurant" in reply("I am allergic to cashews")


def test_no_reply_describes_how_the_restaurants_kitchen_works():
    for text in every_allergy_text():
        low = text.lower()
        for phrase in ("separate", "utensil", "dedicated", "gloves", "we prepare", "our chef", "we use only", "we never", "we always"):
            assert phrase not in low, (phrase, text[:100])


def test_dietary_preferences_and_medical_allergies_stay_distinct():
    pref = allergy.safety_note(detect_allergy("any gluten free options"))
    assert "not a guarantee" in pref and "celiac" in pref                      # the preference answer says what the label is NOT
    assert detect_allergy("any gluten free options").triggered is False
    assert detect_allergy("I have celiac disease, any gluten free options?").triggered is True


# ---- the sample documents and FAQ must not assert unverified handling practices ----------------------------

RETIRED_DOC_CLAIMS = [
    r"separate (?:pan|section|utensil|kitchen)", r"naturally gluten", r"(?:nut|dairy)[- ]free (?:option|dish)es?\b",
    r"can be prepared without", r"prepared without butter", r"leave out butter", r"ask the server to prepare",
    r"clean pans", r"(?:tandoor|bread station).{0,40}shared", r"so the chef can be informed", r"kitchen handles nuts",
    r"several dishes made without onion, garlic or root", r"prepared in a separate",
]


def _sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if x.strip()]


@pytest.fixture(scope="module")
def sample_texts():
    from faq_loader import load_faq_pairs
    docs = {Path(f).name: Path(f).read_text(encoding="utf-8") for f in glob.glob(str(ROOT / "knowledge" / "*.md"))}
    faq = {f"FAQ #{i}": t for i, t in enumerate(load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf")), start=1)}
    return {**docs, **faq}


def test_sample_sources_make_no_unverified_handling_or_free_from_claims(sample_texts):
    for name, text in sample_texts.items():
        for pattern in RETIRED_DOC_CLAIMS:
            found = re.search(pattern, text, re.I)
            assert not found, f"{name}: unverified claim {found.group(0)!r}"


def test_the_faq_source_script_has_the_same_clean_text_as_the_pdf():
    """The PDF is generated from scripts/build_faq_pdf.py: a claim cannot survive in the source while hidden from the PDF."""
    source = (ROOT / "scripts" / "build_faq_pdf.py").read_text(encoding="utf-8")
    flat = re.sub(r"\"\s*\n\s*\"", "", source)
    for pattern in RETIRED_DOC_CLAIMS:
        assert not re.search(pattern, flat, re.I), pattern


def test_allergens_document_opens_with_the_illustrative_disclaimer():
    text = (ROOT / "knowledge" / "allergens_and_diets.md").read_text(encoding="utf-8")
    first = text.split("## ")[0]
    for must in ("illustrative sample data", "has not been verified by the restaurant", "confirmed with restaurant staff", "not how the kitchen handles food"):
        assert must in first, must
    assert "does not list any dish as nut-free" in text


def test_jain_thali_and_jain_paneer_lababdar_are_never_given_the_same_description(sample_texts):
    """The Jain Thali is described as without onion, garlic AND root vegetables; the Jain Paneer Lababdar only without onion or garlic."""
    menu = {r["name"]: r["description"] for r in csv.DictReader(open(ROOT / "menu.csv", newline="", encoding="utf-8"))}
    assert "root vegetables" in menu["Jain Thali"] and "root" not in menu["Jain Paneer Lababdar"]
    for name, text in sample_texts.items():
        for sentence in _sentences(text):
            if "root vegetable" in sentence:
                assert "Jain Thali" in sentence, f"{name}: 'root vegetables' without naming the Jain Thali: {sentence}"
            if "Lababdar" in sentence and "root vegetable" in sentence:
                after = sentence[sentence.index("Lababdar"):]
                assert "root vegetable" not in after, f"{name}: root vegetables attributed to the Lababdar: {sentence}"


def test_recipe_information_is_kept_apart_from_kitchen_handling(sample_texts):
    """Wherever a sample source mentions a gluten-free / vegan / Jain label near an allergy topic it says the label is a recipe label."""
    allergens = sample_texts["allergens_and_diets.md"]
    assert re.search(r"recipe as listed, not the kitchen's handling", allergens)
    assert "not a verified statement that a dish is free of dairy" in allergens
    assert "does not describe how fish and shellfish are kept apart" in allergens
    assert "do not describe how Jain dishes are prepared in the kitchen" in allergens
    faq13 = sample_texts["FAQ #13"]
    assert "ask restaurant staff before ordering" in faq13 and "cannot promise that a dish can be changed" in faq13
    assert "prepare dishes without" not in faq13
    faq16 = sample_texts["FAQ #16"]
    assert "cannot promise that any dish is free of gluten or of cross-contact" in faq16 and "naturally" not in faq16


# ---- every evaluation row whose expected answer changed is documented ---------------------------------------

CHANGED_EVAL_ROWS = {"data/kb_gold.csv": ["k012", "k028"], "data/kb_holdout.csv": ["h009", "h012", "h047", "h060"]}


def test_changed_evaluation_rows_are_documented_and_still_answerable_from_the_new_text(sample_texts):
    from kb_eval import contains, load_gold
    report = (ROOT / "reports" / "knowledge_claims_revision.md").read_text(encoding="utf-8")
    corpus = " ".join(sample_texts.values())
    for path, ids in CHANGED_EVAL_ROWS.items():
        rows = {g.id: g for g in load_gold(ROOT / path)}
        for row_id in ids:
            assert row_id in report, f"{row_id} is not documented in reports/knowledge_claims_revision.md"
            assert contains(corpus, rows[row_id].phrase), f"{row_id}: expected phrase missing from the sources"


def test_faq_15_does_not_imply_the_kitchen_can_customise_dishes(sample_texts):
    """FAQ #15 answers 'Can you accommodate Jain diets?' from the menu descriptions only, labelled as unverified sample data."""
    answer = split_question_answer(sample_texts["FAQ #15"])[1]
    assert not answer.lower().startswith("yes")                                   # no 'Yes' that could read as a promise to customise
    for must in ("illustrative sample menu", "have not been verified by the restaurant", "is not established here",
                 "confirm directly with restaurant staff before ordering"):
        assert must in answer, must
    assert "Jain Thali, described as made without onion, garlic or root vegetables" in answer
    assert "Jain Paneer Lababdar, described as made without onion or garlic" in answer
    assert not re.search(r"\b(?:we|our chef|the chef|the kitchen) (?:can|will)\b", answer, re.I)


# ============================================================
# R1-R6 regression tests (fresh wording, written after the holdout diagnosis; none of these is a holdout row)
# ============================================================

R_TRIGGERS = {
    "R1 symptoms": [
        "my throat gets tight after eating cashews",
        "cashew curry makes my lips tingle",
        "I feel nauseous whenever I eat shrimp",
        "stomach cramps after sesame, is it in the chutney",
    ],
    "R2 determiners": [
        "I can't eat any nuts at all",
        "please make sure there is no dairy in anything",
        "I must avoid all kinds of shellfish",
        "does the kitchen mention each allergen like peanuts to the chef",
    ],
    "R3 doubled-letter typos": [
        "I am alergic to peanutt",
        "allergic to shrimpp",
        "severe reaction to cashhew",
    ],
    "R4 hinglish contains": [
        "paneer tikka mein kaju istemal hota hai kya",
        "sabzi mein moongfali daalte hain kya",
    ],
    "R5 hinglish avoid verb": [
        "mujhe shrimp avoid karna hai",
        "main dahi se bachna chahta hoon, dairy skip karni hai",
    ],
    "R6 devanagari": [
        "मुझे मूंगफली से एलर्जी है",
        "क्या इसमें काजू डाला जाता है",
        "ग्लूटेन से मुझे रिएक्शन होता है",
    ],
}
R_TRIGGER_CASES = [(rule, text) for rule, texts in R_TRIGGERS.items() for text in texts]

R_NEGATIVES = [
    "Does the menu mention egg curry prices?",
    "I am ill-tempered because the biryani was late",
    "do you serve all the vegetarian starters",
    "what is the price of every dessert",
    "the soup made me smile",
    "table for four, my family loves butter chicken",
    "क्या आप गेहूं की रोटी मेन्यू में रखते हैं",
    "kitne baje khulta hai restaurant",
    "do you have any kind of sweet dishes",
    "yummy dessert, the pistachio kulfi was lovely",
]

R_GLUTEN_PREFERENCE = [
    "ग्लूटेन फ्री खाना चाहिए",
    "gluten free khana hai kya",
    "need something gluten free tonight",
]


@pytest.mark.parametrize("rule,text", R_TRIGGER_CASES)
def test_r1_to_r6_new_phrasings_trigger_the_handler(rule, text):
    assert detect_allergy(text).triggered, f"{rule}: {text}"


@pytest.mark.parametrize("text", R_NEGATIVES)
def test_r1_to_r6_do_not_create_false_positives(text):
    assert not detect_allergy(text).triggered, text


@pytest.mark.parametrize("text", R_GLUTEN_PREFERENCE)
def test_r1_to_r6_keep_gluten_preference_a_preference(text):
    detection = detect_allergy(text)
    assert not detection.triggered and detection.gluten_preference, text


def test_r1_symptom_words_need_an_allergen_word():
    assert not detect_allergy("my stomach hurts, it is itchy outside").triggered
    assert not detect_allergy("it is itchy and crowded outside the restaurant").triggered
    assert detect_allergy("cashews make me itch").triggered


def test_r3_collapsed_typos_never_match_ordinary_words_in_the_real_text():
    """The collapse rule is exact-match after removing doubled letters; scan every FAQ and menu word it could touch."""
    texts = [q for q in (split_question_answer(t)[0] for t in load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf")))]
    for path in glob.glob(str(ROOT / "knowledge" / "*.md")):
        texts += Path(path).read_text(encoding="utf-8").splitlines()
    exact = [p for p, *_ in allergy._compiled_aliases()]
    words = {w for t in texts for w in re.findall(r"[a-z]{5,}", allergy.normalize(t))}
    collisions = [w for w in sorted(words) if allergy._collapse_hits(w, []) and not any(p.fullmatch(w) for p in exact)]
    assert not collisions, collisions


def test_r6_devanagari_ordinary_questions_are_not_triggers():
    for text in ["क्या आप शाकाहारी खाना देते हैं", "टेबल बुक करना है", "पार्किंग कहाँ है", "बिरयानी में कितना समय लगता है"]:
        assert not detect_allergy(text).triggered, text


def test_r1_to_r6_new_triggers_get_the_same_guarded_reply():
    """The reply half is deliberately untouched: a newly caught message gets the usual deterministic, guarded reply."""
    for rule, text in R_TRIGGER_CASES:
        text_out = allergy.build_reply(detect_allergy(text))
        assert allergy.reply_is_acceptable(text_out), (rule, text)
        assert any(line in text_out for line in allergy.STAFF_LINES), (rule, text)
        assert RETIRED_PLACEHOLDER_PHONE not in text_out and not allergy._PHONE_LIKE.search(text_out), (rule, text)
