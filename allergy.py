"""
Allergy safety: notice allergy / avoidance / ingredient questions and answer them deterministically.

Why this exists
---------------
A guest who writes "I am allergic to cashews. Which dishes should I avoid?" used to be sent to the menu
RECOMMENDER, which answered "You might enjoy: ...". The intent classifier has no allergy class (it was
never trained on one) and the menu parser has no idea of negation ("without", "no", "avoid"), so a question
about what to AVOID looked like a request for dishes.

The design, and why it is rules and not a model
-----------------------------------------------
* The cost of a mistake is lopsided. Missing an allergy question can hurt someone; wrongly treating an
  ordinary question as an allergy question only costs one extra, safe, slightly irrelevant answer. So we want
  HIGH RECALL and fully predictable behaviour: a deterministic detector, tested sentence by sentence.
* It runs BEFORE the intent classifier and before the booking / cancel flows, so an allergy message is never
  absorbed as a booking "special request" (and so is never stored; see "What we do NOT store").
* The answer is a fixed template filled with facts from `data/allergen_matrix.csv`. No language model is used
  here, so the answer cannot be invented.

What the answer is allowed to say (and what never)
--------------------------------------------------
Allowed: which dishes our records list as CONTAINING / possibly containing an allergen, and that the guest
must confirm with staff. NEVER: that a dish is safe, free of, suitable, or recommended. Missing information is
"unknown", and unknown is never read as "free". `reply_is_acceptable` is a last-line check that enforces this
on every reply.

The matrix is ILLUSTRATIVE SAMPLE DATA. It was built only from facts in the project's sample documents
(knowledge/*.md and menu.csv descriptions); each row carries the sentence it came from. It MUST be verified by
the restaurant before any real-world use. Nothing in this module can mark it as verified: every reply says "illustrative
sample records, which have not yet been verified by the restaurant", and no flag or setting changes that wording.
Changing it is a deliberate edit of the templates below, to be made only after a real verification (see README).

What the replies do and do not claim
------------------------------------
They state only (1) what the sample records say, always qualified as above, and (2) what the bot itself knows: that it
cannot confirm anything is allergen-free, that cross-contact can happen in any kitchen, and that the guest should
speak directly with restaurant staff. They never describe the restaurant's kitchen practices (separate pans, separate
utensils, dedicated areas, changing a dish...), because nothing here verifies them, and they contain no phone number,
because the only number in the project is a placeholder.

What we do NOT store
--------------------
Nothing about a guest's allergy is written to the database or to a log: not in booking notes, not in the
complaint table, and the feedback table receives a placeholder instead of the question text (see app.py).
"""

import csv
import difflib
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MATRIX_PATH = ROOT / "data" / "allergen_matrix.csv"
MENU_PATH = ROOT / "menu.csv"

STATUSES = ("contains", "may_contain")      # there is deliberately NO "free" status: absence of a row means "unknown"

# ============================================================
# THE LEXICON
# ============================================================
# canonical key -> (short name for replies, Hinglish name, STRONG aliases, WEAK aliases)
#   STRONG: names the allergen itself ("nuts", "kaju"): enough, with an avoidance / contains cue, to trigger.
#   WEAK:   an ingredient that is often just part of a dish ("butter", "paneer", "til"): counts only together
#           with an explicit allergy cue, so "paneer tikka" or "a guest called Til" never triggers anything.
ALLERGENS = {
    "tree_nuts": ("nuts", "nuts (kaju, badam jaise)",
                  ["nut", "tree nut", "cashew", "kaju", "kaaju", "kajoo", "almond", "badam", "baadam", "badaam", "pistachio",
                   "pista", "walnut", "akhrot", "akhrod", "hazelnut", "pecan", "macadamia"],
                  ["dry fruit", "dryfruit", "mewa", "meva"]),
    "peanuts": ("peanuts", "moongphali (peanuts)",
                ["peanut", "groundnut", "ground nut", "moongphali", "moongfali", "mungphali", "mungfali", "moongphalli",
                 "mumphali", "singdana", "shengdana", "sing dana"],
                []),
    "dairy": ("dairy (milk products)", "dairy (doodh se bani cheezein)",
              ["dairy", "milk", "doodh", "dudh", "lactose", "milk product"],
              ["butter", "makhan", "ghee", "cream", "malai", "cheese", "paneer", "curd", "dahi", "yogurt", "yoghurt",
               "khoya", "mawa", "diary"]),
    "gluten": ("gluten (wheat)", "gluten (gehun)",
               ["gluten", "wheat", "gehun", "gehu", "maida"],
               ["atta", "flour"]),
    "fish": ("fish", "machhli (fish)", ["fish", "machhli", "machli", "machchi", "macchi", "machhi"], []),
    "shellfish": ("shellfish", "shellfish (jhinga, kekda)",
                  ["shellfish", "shell fish", "prawn", "shrimp", "jhinga", "jheenga", "jhinghe", "crab", "kekda", "lobster",
                   "crustacean"],
                  []),
    "egg": ("egg", "anda (egg)", ["egg", "anda", "ande", "eggless"], []),
    "soy": ("soy", "soy", ["soy", "soya", "soybean", "soy sauce"], []),
    "sesame": ("sesame", "til (sesame)", ["sesame", "sesame seed", "gingelly"], ["til"]),
    "mustard": ("mustard", "sarson (mustard)", ["mustard", "mustard oil", "sarson", "sarso"], ["rai"]),     # "rai" is also a surname
}
SEAFOOD = ("seafood", "sea food")                          # means fish AND shellfish
ALLERGEN_ORDER = list(ALLERGENS)

# Devanagari spellings (substring match: Devanagari vowel signs are not "word characters" for regexes)
DEVANAGARI = {
    "काजू": "tree_nuts", "बादाम": "tree_nuts", "पिस्ता": "tree_nuts", "अखरोट": "tree_nuts",
    "मूंगफली": "peanuts", "मुंगफली": "peanuts", "दूध": "dairy", "गेहूं": "gluten", "गेहू": "gluten", "मैदा": "gluten",
    "मछली": "fish", "झींगा": "shellfish", "अंडा": "egg", "अंडे": "egg", "सोया": "soy",
}
DEVANAGARI_CUE = re.compile(r"[एऐअ]लर्ज")                 # एलर्जी / ऐलर्जी / अलर्जी
DEVANAGARI_AVOID = ("नहीं", "बिना", "मत", "नही")

# ---- cues that say "this is about health" (enough on their own)
MEDICAL = [re.compile(p) for p in (
    r"\b[ae]l+[ae]?r+[gj]\w*",                               # allergy, allergic, alergy, allerji, allergik, elerji, allergens
    r"\b[ae]l+e?[gj]i\w*",                                   # aleji, alegi
    r"\bintoler\w*|\bintolran\w*",                           # intolerant, intolerance, intolerent
    r"\bc[eo]*l[ie]*a[ck]\w*",                               # celiac, coeliac, celiak
    r"\banaphyla\w*|\banaphlax\w*|\bepi ?pen\b|\bauto ?injector",
    r"\b(?:cant|cannot|can not|unable to|not able to|not allowed to|isnt allowed to)\s+(?:eat|have|take|consume|tolerate|digest|touch|handle)\b",
    r"\b(?:reaction|swelling|swollen|hives|rash|vomiting|breathless|breath\w*|wheez\w*)\b",
    r"\bparhez\w*|\bparhej\w*",
    r"\bnahi?n?\s+kha\s*(?:sakt|skt|pat)\w*",                # nahi kha sakta / sakte / sakti
)]
EMERGENCY = re.compile(
    r"\b(?:reaction|swelling|swollen|hives|anaphyla\w*|anaphlax\w*|epi ?pen|auto ?injector|breathless|breath\w*|wheez\w*|"
    r"hospital|emergency|vomiting)\b")
# soft cues: only meaningful next to an allergen word ("safe for nuts?", "kaju se dikkat")
SOFT = re.compile(
    r"\b(?:safe|surakshit|harmless|harm|nuksan\w*|dikkat|taklif|pareshani|bimar\w*|sick|react\w*|sensitiv\w*|"
    r"doctor|physician|medical\w*|nutritionist|dietician|dietitian)\b")

# ---- avoidance / contains syntax around an allergen mention (needs a STRONG allergen word)
_FILLER = r"(?:(?:any|the|a|an|kisi|koi|ke|ka|ki|bhi|more|extra|added|kind of|type of)\s+){0,2}"
BEFORE_AVOID = re.compile(
    r"(?:\b(?:without|w/o|wo|no|zero|avoid(?:ing)?|skip|exclud(?:e|ing)|except|minus|remove|removing|bina|binaa|bagair|"
    r"free (?:of|from)|(?:dont|do not|doesnt|does not|never|wont|will not) (?:eat|have|take|want|like|touch))\b\s*"
    + _FILLER + r")\s*$")
AFTER_AVOID = re.compile(
    r"^\s*(?:(?:bilkul|zara|bhi|ek bhi|thoda|thodi|bilkul bhi)\s+){0,2}"
    r"(?:free\b|nahi\b|nahin\b|nai\b|mat\b|na (?:ho|daalna|dalna|daalo|dalo)\b|ke bina\b|se bach\w*|(?:ko )?hata\w*)")
BEFORE_CONTAINS = re.compile(
    r"(?:\b(?:contains?|containing|made (?:with|from|using)|cooked (?:in|with)|uses?|using|includes?|including|ingredients?)\b\s*"
    + _FILLER + r"(?:\w+\s+){0,3})\s*$")
BEFORE_HAS = re.compile(r"\bdish\s+(?:has|have|had|got)\s+(?:any\s+)?\s*$", re.I)    # also the DISH placeholder      # "does the <dish> have dairy"
AFTER_CONTAINS = re.compile(
    r"^\s*(?:(?:oil|butter|paste|tel|tail|ka|ki|ke)\s+){0,2}(?:use\b|in it\b|in (?:the |this |that )?dish\b|in (?:the |this |that )?\w+|inside\b|"
    r"(?:is |are |was )?used\b|wali\b|wale\b|wala\b|hai kya\b|hain kya\b|hai\b|hain\b|hota\b|hoti\b|hote\b|daalte\b|dalte\b|"
    r"daalta\b|dalta\b|use karte\b|istemal\b|padta\b|padti\b|mein hai\b)")

HINGLISH_MARKERS = {
    "hai", "hain", "kya", "nahi", "nahin", "mujhe", "mere", "meri", "mera", "kaunsi", "kaunse", "kaun", "wali", "wale", "wala",
    "bina", "chahiye", "khaun", "khana", "khane", "sakta", "sakte", "sakti", "bacche", "bachche", "bacha", "kuch", "aap",
    "aapke", "mat", "daalte", "dalte", "milega", "milta", "milti", "batao", "bataiye", "karu", "karun", "leni", "lena",
    "hum", "humko", "hume", "hoti", "hota", "hote", "se", "ko", "dikkat", "parhez", "dost", "beta", "beti", "bhai",
}
_HINGLISH_STRONG = {"hai", "hain", "kya", "nahi", "nahin", "mujhe", "mere", "meri", "mera", "kaunsi", "kaunse", "wali", "wale",
                    "bina", "chahiye", "khaun", "sakta", "sakte", "sakti", "bacche", "bachche", "batao", "bataiye", "karu", "leni"}

# long allergen words may carry a typo ("cashwes", "peanutt", "glutan", "lactos"); short ones never fuzz, so
# "what" can never become "wheat" and "mild" can never become "milk".
FUZZY_MIN_LEN = 6
FUZZY_CUTOFF = 0.80


# ============================================================
# NORMALISING
# ============================================================

def normalize(text):
    """Lower-case, strip Latin accents, unify quotes, split hyphens, squeeze repeats ("nutsss" -> "nutss")."""
    text = unicodedata.normalize("NFKC", text or "")
    out = []
    for ch in unicodedata.normalize("NFD", text):
        if unicodedata.category(ch) == "Mn" and out and out[-1].isascii():
            continue                                         # accent on a Latin letter: drop (leave Devanagari signs alone)
        out.append(ch)
    text = "".join(out).lower().replace("’", "'").replace("`", "'")
    text = re.sub(r"(\w)'(\w)", r"\1\2", text)               # can't -> cant, don't -> dont
    text = re.sub(r"[-_/]", " ", text)
    # punctuation -> space, but keep letters, digits and combining marks (Devanagari vowel signs are marks, not \w)
    text = "".join(ch if ch.isalnum() or ch.isspace() or unicodedata.category(ch).startswith("M") else " " for ch in text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# MENU / DISH NAMES (so "Kerala Prawn Curry" is a dish, not a shellfish mention)
# ============================================================

@lru_cache(maxsize=1)
def dish_names():
    with open(MENU_PATH, newline="", encoding="utf-8") as f:
        return tuple(row["name"] for row in csv.DictReader(f))


@lru_cache(maxsize=1)
def _dish_phrases():
    """normalised phrase -> set of dish names it can refer to: the full name and every run of 2+ words ("fish curry")."""
    phrases = {}
    for name in dish_names():
        words = normalize(name).split()
        for i in range(len(words)):
            for j in range(i + 2 if len(words) > 1 else i + 1, len(words) + 1):
                if j - i >= 2 or len(words) == 1:
                    phrases.setdefault(" ".join(words[i:j]), set()).add(name)
    return phrases


def _mask_dishes(text):
    """-> (text with every dish mention replaced by 'DISH', sorted dish names mentioned). Longest phrases first."""
    found, masked = set(), text
    for phrase in sorted(_dish_phrases(), key=len, reverse=True):
        pattern = r"\b" + re.escape(phrase) + r"s?\b"
        if re.search(pattern, masked):
            found |= _dish_phrases()[phrase]
            masked = re.sub(pattern, " DISH ", masked)
    return re.sub(r"\s+", " ", masked).strip(), sorted(found)


# ============================================================
# DETECTION
# ============================================================

@dataclass(frozen=True)
class AllergyDetection:
    triggered: bool
    reason: str = ""                  # medical | avoid | contains | unspecified | ""
    allergens: tuple = ()             # canonical keys, in ALLERGEN_ORDER
    dishes: tuple = ()                # dish names mentioned
    emergency: bool = False
    hinglish: bool = False
    gluten_preference: bool = False   # an ordinary "gluten free options" question (NOT triggered; gets a cross-contact note)
    allergen_mentioned: bool = False  # a strong allergen word outside a dish name (for the safety note on other answers)


def _alias_pattern(alias):
    return re.compile(r"\b" + re.escape(alias) + r"(?:e?s{1,3})?\b")


@lru_cache(maxsize=1)
def _compiled_aliases():
    """[(pattern, canonical, strong?)] longest alias first so 'peanut butter' is not read as 'butter'."""
    entries = []
    for key, (_, _, strong, weak) in ALLERGENS.items():
        entries += [(a, key, True) for a in strong] + [(a, key, False) for a in weak]
    entries.sort(key=lambda e: len(e[0]), reverse=True)
    return [(_alias_pattern(a), key, is_strong, a) for a, key, is_strong in entries]


@lru_cache(maxsize=1)
def _fuzzy_targets():
    words = []
    for key, (_, _, strong, _) in ALLERGENS.items():
        words += [(a, key) for a in strong if " " not in a and len(a) >= FUZZY_MIN_LEN]
    words += [("seafood", "seafood")]
    return tuple(words)


def _fuzzy_hits(text, taken):
    """Typo-tolerant matches for long allergen words, on tokens not already matched exactly."""
    hits = []
    for match in re.finditer(r"[a-z]{%d,}" % FUZZY_MIN_LEN, text):
        token, start = match.group(0), match.start()
        if any(s <= start < e for s, e in taken):
            continue
        for target, key in _fuzzy_targets():
            if token[0] != target[0] or abs(len(token) - len(target)) > 2:
                continue
            base = token[:-1] if token.endswith("s") else token
            if max(difflib.SequenceMatcher(None, w, target).ratio() for w in (token, base)) >= FUZZY_CUTOFF:
                hits.append((start, match.end(), key, True, target, True))
                break
    return hits


def _mentions(text):
    """Every allergen mention in the (dish-masked) text: (start, end, key, strong, alias, fuzzy)."""
    found, taken = [], []
    for pattern, key, strong, alias in _compiled_aliases():
        for m in pattern.finditer(text):
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), m.end(), key, strong, alias, False))
    found += _fuzzy_hits(text, taken)
    for m in re.finditer(r"\bsea ?food\b", text):
        found.append((m.start(), m.end(), "fish", True, "seafood", False))
        found.append((m.start(), m.end(), "shellfish", True, "seafood", False))
    return sorted(found)


def _is_hinglish(raw, norm):
    if re.search(r"[ऀ-ॿ]", raw or ""):
        return True
    tokens = set(norm.split())
    return bool(tokens & _HINGLISH_STRONG) or len(tokens & HINGLISH_MARKERS) >= 2


def detect_allergy(text):
    """
    Decide whether a message is an allergy / avoidance / "does it contain" question.
    Pure function of the text (and the menu's dish names). Never raises.
    """
    raw = text or ""
    norm = normalize(raw)
    hinglish = _is_hinglish(raw, norm)
    masked, dishes = _mask_dishes(norm)
    mentions = _mentions(masked)

    allergens = {m[2] for m in mentions}
    for glyphs, key in DEVANAGARI.items():
        if glyphs in raw:
            allergens.add(key)
    strong_mentions = [m for m in mentions if m[3]]
    allergen_mentioned = bool(strong_mentions) or any(g in raw for g in DEVANAGARI)

    medical = any(p.search(masked) for p in MEDICAL) or bool(DEVANAGARI_CUE.search(raw))
    if re.search(r"\bc[eo]*l[ie]*a[ck]\w*", masked):
        allergens.add("gluten")                              # celiac disease is about gluten
    soft = bool(SOFT.search(masked)) and bool(allergens)
    emergency = bool(EMERGENCY.search(masked))

    avoid = contains = False
    for start, end, _key, strong, alias, _fuzzy in mentions:
        if not strong:
            continue                              # "without butter" / "I don't like paneer": a taste, not an allergy
        before, after = masked[max(0, start - 45):start], masked[end:end + 30]
        if alias == "eggless" or BEFORE_AVOID.search(before) or AFTER_AVOID.search(after):
            avoid = True
        if BEFORE_CONTAINS.search(before) or BEFORE_HAS.search(before) or AFTER_CONTAINS.search(after):
            contains = True
    if any(g in raw for g in DEVANAGARI) and any(w in raw for w in DEVANAGARI_AVOID):
        avoid = True

    base = dict(allergens=tuple(k for k in ALLERGEN_ORDER if k in allergens), dishes=tuple(dishes), emergency=emergency,
                hinglish=hinglish, allergen_mentioned=allergen_mentioned)

    if medical or soft:
        return AllergyDetection(True, "medical", **base)
    if avoid or contains:
        only_gluten = set(allergens) == {"gluten"}
        if only_gluten and avoid and not contains:
            return AllergyDetection(False, gluten_preference=True, **base)      # "gluten free options": menu + a note
        return AllergyDetection(True, "avoid" if avoid else "contains", **base)
    return AllergyDetection(False, **base)


# ============================================================
# THE MATRIX
# ============================================================

class AllergenMatrix:
    """dish x allergen -> "contains" | "may_contain" | "unknown". Anything not documented is "unknown", never "free"."""

    def __init__(self, rows):
        self._facts = {}
        for row in rows:
            status, allergen = row["status"].strip(), row["allergen"].strip()
            if status not in STATUSES:
                raise ValueError(f"allergen matrix: status must be one of {STATUSES}, got {status!r} (there is no 'free' status)")
            if allergen not in ALLERGENS:
                raise ValueError(f"allergen matrix: unknown allergen {allergen!r}")
            self._facts[(row["dish"].strip().lower(), allergen)] = status

    @classmethod
    def load(cls, path=MATRIX_PATH):
        with open(path, newline="", encoding="utf-8") as f:
            return cls(list(csv.DictReader(f)))

    def status(self, dish, allergen):
        return self._facts.get((dish.strip().lower(), allergen), "unknown")

    def dishes_with(self, allergen):
        """{"contains": [dish, ...], "may_contain": [dish, ...]} using the menu's spelling and order."""
        out = {s: [] for s in STATUSES}
        for dish in dish_names():
            status = self.status(dish, allergen)
            if status in out:
                out[status].append(dish)
        return out

    def facts_for_dish(self, dish):
        """{allergen: status} for the documented facts about one dish."""
        return {a: self.status(dish, a) for a in ALLERGEN_ORDER if self.status(dish, a) != "unknown"}


@lru_cache(maxsize=1)
def default_matrix():
    return AllergenMatrix.load()


# ============================================================
# THE REPLY (fixed templates; the only variable parts are facts from the matrix)
# ============================================================

def _names(keys, lang):
    idx = 1 if lang == "hi" else 0
    return ", ".join(ALLERGENS[k][idx] for k in keys)


def _join(items, lang="en"):
    items = list(items)
    word = " aur " if lang == "hi" else " and "
    return ", ".join(items[:-1]) + word + items[-1] if len(items) > 1 else (items[0] if items else "")


# The qualifier is part of EVERY sentence that reports a record. It is a constant on purpose: there is no setting that
# turns it off.
SAMPLE_RECORDS = "according to our illustrative sample records, which have not yet been verified by the restaurant,"
SAMPLE_RECORDS_HI = "hamare illustrative sample records ke hisaab se, jinhe restaurant ne abhi verify nahi kiya hai,"

_EN = {
    "thanks": "Thank you for telling me. 🙏",
    "list": "**{a}**: " + SAMPLE_RECORDS + " these dishes contain it: {dishes}. {may}This list may be incomplete or wrong, so other dishes can contain it too.",
    "may": "These may also contain it: {dishes}. ",
    "nolist": "**{a}**: my illustrative sample records, which have not yet been verified by the restaurant, have no dish-level information on this, so I cannot tell you which dishes contain it.",
    "dish_contains": "According to our illustrative sample records, which have not yet been verified by the restaurant, **{dish}** contains {a}. Please avoid it.",
    "dish_may": "According to our illustrative sample records, which have not yet been verified by the restaurant, **{dish}** may contain {a}. Please avoid it unless restaurant staff confirm otherwise.",
    "dish_unknown": "I do not have confirmed information on whether **{dish}** contains {a}. Please ask restaurant staff before ordering.",
    "dish_facts": "According to our illustrative sample records, which have not yet been verified by the restaurant, **{dish}** {facts}. I have no information on anything not listed.",
    "dish_nofacts": "I have no confirmed allergen information for **{dish}**. Please ask restaurant staff before ordering.",
    "cannot": "I cannot confirm that any dish is free of {a}.",
    "which": "Please tell me which ingredient you need to avoid (for example nuts, dairy, gluten, fish or shellfish) and I will share what our illustrative sample records say, although the restaurant has not yet verified them.",
    "crosscontact": "Cross-contact between ingredients can happen in any kitchen, so I cannot promise that any dish is completely free of traces.",
    "escalate": "Please speak directly with restaurant staff about your allergy before you order.",
    "emergency": "🚨 If you or someone with you is having a reaction right now, please call emergency services immediately (112 in India).",
    "booking": "I have not saved this in your booking, so please tell restaurant staff directly before you order.",
    "gluten_note": "ℹ️ **Gluten note:** a \"gluten-free\" label on the menu is not a guarantee that a dish is safe for celiac disease or a gluten allergy, because cross-contact can happen in any kitchen. If this matters to you, please tell me or speak directly with restaurant staff before ordering.",
    "allergen_note": "ℹ️ If you have an allergy, please speak directly with restaurant staff before ordering. Cross-contact can happen in any kitchen.",
}
_HI = {
    "thanks": "Batane ke liye shukriya. 🙏",
    "list": "**{a}**: " + SAMPLE_RECORDS_HI + " in dishes mein yeh hota hai: {dishes}. {may}Yeh list adhoori ya galat ho sakti hai, isliye doosri dishes mein bhi ho sakta hai.",
    "may": "In mein bhi ho sakta hai: {dishes}. ",
    "nolist": "**{a}**: hamare illustrative sample records mein (jinhe restaurant ne abhi verify nahi kiya hai) iske baare mein dish-wise jaankari nahi hai, isliye main nahi bata sakta ki kin dishes mein yeh hota hai.",
    "dish_contains": "Hamare illustrative sample records ke hisaab se, jinhe restaurant ne abhi verify nahi kiya hai, **{dish}** mein {a} hota hai. Kripya ise avoid karein.",
    "dish_may": "Hamare illustrative sample records ke hisaab se, jinhe restaurant ne abhi verify nahi kiya hai, **{dish}** mein {a} ho sakta hai. Jab tak restaurant ka staff pakka na bataye, ise avoid karein.",
    "dish_unknown": "**{dish}** mein {a} hai ya nahi, iski pakki jaankari mere paas nahi hai. Order se pehle kripya restaurant staff se poochhein.",
    "dish_facts": "Hamare illustrative sample records ke hisaab se, jinhe restaurant ne abhi verify nahi kiya hai, **{dish}** mein {facts}. Jo yahan nahi likha, uski mere paas koi jaankari nahi hai.",
    "dish_nofacts": "**{dish}** ke allergen ki pakki jaankari mere paas nahi hai. Order se pehle kripya restaurant staff se poochhein.",
    "cannot": "Main kisi bhi dish ke baare mein pakka nahi keh sakta ki usmein {a} bilkul nahi hai.",
    "which": "Kripya bataiye aapko kis cheez se bachna hai (jaise nuts, dairy, gluten, fish ya shellfish), main apne illustrative sample records ke hisaab se bata dunga, halaanki restaurant ne unhe abhi verify nahi kiya hai.",
    "crosscontact": "Kisi bhi kitchen mein cheezon ka cross-contact ho sakta hai, isliye main kisi bhi dish ke liye poori guarantee nahi de sakta.",
    "escalate": "Order se pehle kripya seedhe restaurant staff se baat karein aur unhein apni allergy ke baare mein batayein.",
    "emergency": "🚨 Agar abhi kisi ko reaction ho raha hai, toh turant emergency services ko call karein (India mein 112).",
    "booking": "Maine yeh aapki booking mein save nahi kiya hai, isliye order se pehle kripya restaurant staff ko seedhe bataiye.",
    "gluten_note": "ℹ️ **Gluten ke baare mein:** menu par \"gluten-free\" ka label celiac ya gluten allergy ke liye surakshit hone ki guarantee nahi hai, kyunki kisi bhi kitchen mein cross-contact ho sakta hai. Agar yeh aapke liye zaroori hai, toh mujhe batayein ya order se pehle seedhe restaurant staff se baat karein.",
    "allergen_note": "ℹ️ Agar aapko koi allergy hai, toh order se pehle seedhe restaurant staff se baat karein. Kisi bhi kitchen mein cross-contact ho sakta hai.",
}
STAFF_LINES = (_EN["escalate"], _HI["escalate"])        # every allergy reply must contain one of these


def _t(lang):
    return _HI if lang == "hi" else _EN


def _fact_phrase(facts, lang):
    """{allergen: status} -> 'contains dairy and nuts; may contain gluten' (or the Hinglish equivalent)."""
    sure = [a for a, st in facts.items() if st == "contains"]
    maybe = [a for a, st in facts.items() if st == "may_contain"]
    if lang == "hi":
        parts = ([_names([a], lang) + " hota hai" for a in sure] + [_names([a], lang) + " ho sakta hai" for a in maybe])
        return "; ".join(parts)
    parts = []
    if sure:
        parts.append("contains " + _join([_names([a], lang) for a in sure], lang))
    if maybe:
        parts.append("may contain " + _join([_names([a], lang) for a in maybe], lang))
    return "; ".join(parts)


def build_reply(detection, matrix=None, booking_open=False):
    """The complete, deterministic reply to a triggered detection."""
    matrix = matrix or default_matrix()
    lang = "hi" if detection.hinglish else "en"
    T = _t(lang)
    blocks = [T["thanks"]]
    allergens, dishes = list(detection.allergens), list(detection.dishes)

    if dishes:
        for dish in dishes:
            if allergens:
                for a in allergens:
                    status = matrix.status(dish, a)
                    key = {"contains": "dish_contains", "may_contain": "dish_may"}.get(status, "dish_unknown")
                    blocks.append(T[key].format(dish=dish, a=_names([a], lang)))
            else:
                facts = matrix.facts_for_dish(dish)
                blocks.append(T["dish_facts"].format(dish=dish, facts=_fact_phrase(facts, lang)) if facts
                              else T["dish_nofacts"].format(dish=dish))
    elif allergens:
        for a in allergens:
            listed = matrix.dishes_with(a)
            if listed["contains"] or listed["may_contain"]:
                may = T["may"].format(dishes=_join(listed["may_contain"], lang)) if listed["may_contain"] else ""
                blocks.append(T["list"].format(a=_names([a], lang), dishes=_join(listed["contains"], lang) or "-", may=may))
            else:
                blocks.append(T["nolist"].format(a=_names([a], lang)))
    else:
        blocks.append(T["which"])

    if allergens:
        blocks.append(T["cannot"].format(a=_names(allergens, lang)))
    blocks.append(T["crosscontact"])
    blocks.append(T["escalate"])
    if detection.emergency:
        blocks.insert(1, T["emergency"])
    if booking_open:
        blocks.append(T["booking"])
    reply = "\n\n".join(blocks)
    return reply if reply_is_acceptable(reply) else fallback_reply(lang)


def fallback_reply(lang="en"):
    """Used only if a reply ever fails `reply_is_acceptable`: a fixed, always-safe message."""
    T = _t(lang)
    return "\n\n".join([T["thanks"], T["crosscontact"], T["escalate"]])


# ---- the last line of defence ------------------------------------------------------------
_FORBIDDEN = re.compile(
    r"\b(?:you might enjoy|here's what i found|here is what i found|i recommend|recommended|suggest\w*|try the|order the|"
    r"safe|safest|surakshit|suitable|free|without|gluten-free|nut-free|dairy-free|perfect for|good choice|enjoy)\b", re.I)

# Claims about the restaurant that nothing verifies. They were removed from the templates and from the sample documents; this
# list stops them coming back.
RETIRED_CLAIMS = re.compile(
    r"kitchen handles|our kitchen|the kitchen (?:can|will|tells)|so the (?:kitchen|chef)|chef can|separate (?:pan|section|utensil|kitchen)|"
    r"dedicated (?:pan|area|kitchen|fryer)|naturally (?:gluten|nut|dairy)|(?:nut|dairy|gluten)[- ]free (?:option|dish|food|menu)|"
    r"can be (?:prepared|made|cooked|changed) without|describes the recipe only|health matters more|clean pans|gloves|hairnet|"
    r"(?:tandoor|bread station|equipment|fryer|grill)[^.]{0,40}\b(?:shared|separate|dedicated)", re.I)

_PHONE_LIKE = re.compile(r"\+?\d[\d\s().-]{6,}\d")      # 112 is allowed; anything that looks like a phone number is not


def _strip_allowed(text):
    """Remove the fixed sentences that DENY safety ("I cannot confirm that any dish is free of...") before scanning."""
    for template in (_EN["cannot"], _HI["cannot"]):
        pattern = re.escape(template).replace(re.escape("{a}"), r".+?")
        text = re.sub(pattern, " ", text)
    for fixed in (_EN["gluten_note"], _HI["gluten_note"], _EN["crosscontact"], _HI["crosscontact"]):
        text = text.replace(fixed, " ")
    return text


def reply_is_acceptable(reply):
    """
    A reply to an allergy message must (1) tell the guest to speak directly with restaurant staff, (2) contain no phone
    number, (3) contain none of the retired, unverified claims about the restaurant, and (4) contain no recommendation
    or safety claim: no "safe", "free", "suitable", "you might enjoy"...
    """
    if not any(line in reply for line in STAFF_LINES):
        return False
    if _PHONE_LIKE.search(reply) or RETIRED_CLAIMS.search(reply):
        return False
    return not _FORBIDDEN.search(_strip_allowed(reply))


# ============================================================
# DEFENCE IN DEPTH: notes for answers that did NOT come through the allergy handler
# ============================================================

def safety_note(detection):
    """
    A short note to append to an ordinary (menu / FAQ / generated) answer when the question touched an allergen
    or asked for gluten-free food. "" when nothing applies. A triggered detection never gets here: it is answered
    by build_reply instead.
    """
    if detection.triggered:
        return ""
    lang = "hi" if detection.hinglish else "en"
    if detection.gluten_preference:
        return _t(lang)["gluten_note"]
    if detection.allergen_mentioned:
        return _t(lang)["allergen_note"]
    return ""


# stored instead of the guest's words when they give feedback on an allergy answer (see app.py)
PLACEHOLDER_QUESTION = "[health-related question not stored]"
