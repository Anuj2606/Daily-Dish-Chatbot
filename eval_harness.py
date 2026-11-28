"""
Evaluation harness: measure retrieval quality instead of eyeballing it.

Three questions it answers
--------------------------
  1. FAQ search: for a user question, is the right FAQ ranked first?
     (Hit@1, Hit@3, MRR) and does the bot correctly stay silent when no FAQ
     applies? (unanswerable queries + a confidence threshold)
  2. Menu filter parsing: does "veg starters under ₹250" become the right
     constraints?
  3. Menu ranking: for "something creamy and mild", are the right dishes near
     the top? (Recall@k, MRR, nDCG@k)

Good evaluation habits built in
-------------------------------
  * dev / test split: settings (e.g. the abstain threshold) are chosen on
    `dev` only; `test` is reported once.
  * bootstrap confidence intervals: with ~40 queries a 3-point difference may
    just be luck, so every metric comes with an uncertainty range.
  * paired comparison: two systems are compared on the SAME queries.
  * breakdown by query kind (exact / paraphrase / hinglish / typo).

Metric intuition
----------------
  Hit@k : was a correct answer in the top k?           (1 or 0 per query)
  MRR   : 1 / rank of the first correct answer          (1, 0.5, 0.33, ...)
  nDCG@k: like Hit@k but rewards putting MANY relevant items EARLY,
          discounted by log2(rank + 1)
  AUROC : probability that a random answerable query gets a higher top-score
          than a random unanswerable one (1.0 = perfectly separable,
          0.5 = coin flip)
"""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

# ============================================================
# METRICS (per query)
# ============================================================

def hit_at_k(ranked, relevant, k):
    return float(any(i in relevant for i in ranked[:k]))


def reciprocal_rank(ranked, relevant):
    for rank, i in enumerate(ranked, start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def ndcg_at_k(ranked, relevant, k):
    """Binary-relevance nDCG: DCG = sum 1/log2(rank+1) over relevant hits."""
    dcg = sum(1.0 / math.log2(r + 1) for r, i in enumerate(ranked[:k], start=1) if i in relevant)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# ============================================================
# UNCERTAINTY
# ============================================================

def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05):
    """Mean and 95% percentile bootstrap interval (resample queries with replacement)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(values.mean()),
            float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_diff(a, b, n_boot=2000, seed=0):
    """
    Compare two systems on the SAME queries (a[i], b[i] = score on query i).
    Returns (mean difference a-b, ci_low, ci_high, share of resamples where a <= b).
    If the interval contains 0, the difference could be luck.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)), float((means <= 0).mean()))


# ============================================================
# DATASETS
# ============================================================

@dataclass
class FaqQuery:
    query: str
    relevant: frozenset      # acceptable FAQ numbers (1-based); empty = unanswerable
    kind: str                # exact | paraphrase | hinglish | typo | unanswerable | offtopic
    split: str               # dev | test

    @property
    def answerable(self):
        return bool(self.relevant)


def load_faq_eval(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = frozenset(int(x) for x in row["relevant_faqs"].split("|") if x)
            out.append(FaqQuery(row["query"], rel, row["kind"], row["split"]))
    return out


FILTER_FIELDS = ["max_price", "diet", "spice", "gluten_free", "jain", "category"]


def load_filter_eval(path):
    """Rows of (query, expected_filters dict) with the same shape parse_filters returns."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            expected = {
                "max_price": float(row["max_price"]) if row["max_price"] else None,
                "diet": row["diet"] or None,
                "spice": row["spice"] or None,
                "gluten_free": row["gluten_free"].lower() == "true",
                "jain": row["jain"].lower() == "true",
                "category": row["category"] or None,
            }
            out.append((row["query"], expected))
    return out


def load_menu_search_eval(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append((row["query"], frozenset(row["relevant_dishes"].split("|"))))
    return out


# ============================================================
# FAQ RETRIEVAL EVALUATION
# ============================================================

@dataclass
class QueryResult:
    q: FaqQuery
    ranked: list              # document indices (0-based), best first
    top_score: float
    top3: list = field(default_factory=list)  # [(index, score), ...]

    @property
    def hit1(self):
        return hit_at_k([i + 1 for i in self.ranked], self.q.relevant, 1) if self.q.answerable else None


def run_faq_retriever(retriever, queries, preprocess=lambda s: s):
    """Run one retriever over all queries; keep ranking + top score for analysis."""
    results = []
    for q in queries:
        s = retriever.scores(preprocess(q.query))
        order = np.argsort(-s, kind="stable")
        results.append(QueryResult(
            q, [int(i) for i in order], float(s[order[0]]),
            [(int(i), float(s[i])) for i in order[:3]],
        ))
    return results


def faq_metrics(results, split=None, kinds=None):
    """Per-query metric arrays for the ANSWERABLE queries (for CIs / paired tests)."""
    sel = [r for r in results
           if r.q.answerable
           and (split is None or r.q.split == split)
           and (kinds is None or r.q.kind in kinds)]
    rel = lambda r: r.q.relevant  # noqa: E731
    one_based = lambda r: [i + 1 for i in r.ranked]  # noqa: E731
    return {
        "n": len(sel),
        "hit1": [hit_at_k(one_based(r), rel(r), 1) for r in sel],
        "hit3": [hit_at_k(one_based(r), rel(r), 3) for r in sel],
        "mrr": [reciprocal_rank(one_based(r), rel(r)) for r in sel],
    }


def faq_auroc(results, split=None):
    """How well does the top score separate answerable from unanswerable queries?"""
    sel = [r for r in results if split is None or r.q.split == split]
    y = [int(r.q.answerable) for r in sel]
    if len(set(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, [r.top_score for r in sel]))


# ============================================================
# ABSTENTION: "answer, or say I don't know?"
# ============================================================

def decision_outcomes(results, threshold, split=None):
    """
    Apply "answer iff top_score >= threshold" and count what happens.

        correct_answer  : answerable, answered, right FAQ
        wrong_answer    : answerable, answered, wrong FAQ   (bad: confident and wrong)
        missed          : answerable but refused            (user told "I don't know")
        false_accept    : unanswerable but answered anyway  (bad: made-up relevance)
        correct_refusal : unanswerable and refused          (good)
    """
    c = defaultdict(int)
    for r in results:
        if split is not None and r.q.split != split:
            continue
        answered = r.top_score >= threshold
        if r.q.answerable:
            if not answered:
                c["missed"] += 1
            elif r.hit1:
                c["correct_answer"] += 1
            else:
                c["wrong_answer"] += 1
        else:
            c["false_accept" if answered else "correct_refusal"] += 1
    return dict(c)


def utility(outcomes, wrong_cost=1.0, miss_cost=0.3, false_accept_cost=1.0):
    """
    Single number to compare thresholds (costs are assumptions, same style as Level 3):
        right answer +1, wrong answer -1, refusing an answerable query -0.3,
        answering an unanswerable query -1, correctly refusing 0.
    Returned per query so different sample sizes are comparable.
    """
    total = sum(outcomes.values())
    if not total:
        return 0.0
    score = (outcomes.get("correct_answer", 0)
             - wrong_cost * outcomes.get("wrong_answer", 0)
             - miss_cost * outcomes.get("missed", 0)
             - false_accept_cost * outcomes.get("false_accept", 0))
    return score / total


def choose_faq_threshold(results, split="dev", grid=None):
    """Pick the threshold with the best utility on `split` (use dev, never test)."""
    scores = sorted({round(r.top_score, 3) for r in results})
    grid = grid if grid is not None else [0.0] + scores
    best_t, best_u = 0.0, -1e9
    for t in grid:
        u = utility(decision_outcomes(results, t, split))
        if u > best_u + 1e-9:
            best_t, best_u = float(t), u
    return best_t, best_u


# ============================================================
# MENU: FILTER PARSING
# ============================================================

def evaluate_filter_parsing(parse_fn, rows):
    """
    Compare parse_fn(query) with the expected filters.
    Returns exact-match rate, per-field accuracy and the list of failures.
    """
    per_field = defaultdict(list)
    exact, failures = [], []
    for query, expected in rows:
        got = parse_fn(query)
        ok_all = True
        for f in FILTER_FIELDS:
            if f == "max_price":
                ok = got.get(f) == expected[f]
            elif f in ("gluten_free", "jain"):
                ok = bool(got.get(f)) == bool(expected[f])
            else:
                ok = (got.get(f) or None) == (expected[f] or None)
            per_field[f].append(float(ok))
            ok_all &= ok
        exact.append(float(ok_all))
        if not ok_all:
            failures.append((query, {k: v for k, v in expected.items() if v},
                             {k: v for k, v in got.items() if v}))
    return {
        "exact": exact,
        "per_field": {f: float(np.mean(v)) for f, v in per_field.items()},
        "failures": failures,
    }


# ============================================================
# MENU: SEMANTIC RANKING
# ============================================================

def evaluate_menu_ranking(retriever, dish_names, rows, k=3):
    """Per-query Recall@k, MRR and nDCG@(k+2) for one retriever (no hard filters)."""
    out = {"recall": [], "mrr": [], "ndcg": [], "hit1": [], "misses": []}
    for query, relevant in rows:
        s = retriever.scores(query)
        ranked = [dish_names[i] for i in np.argsort(-s, kind="stable")]
        out["recall"].append(recall_at_k(ranked, relevant, k))
        out["mrr"].append(reciprocal_rank(ranked, relevant))
        out["ndcg"].append(ndcg_at_k(ranked, relevant, k + 2))
        out["hit1"].append(hit_at_k(ranked, relevant, 1))
        if not hit_at_k(ranked, relevant, 1):
            out["misses"].append((query, ranked[:3], sorted(relevant)))
    return out


# ============================================================
# END-TO-END: does the user actually get a good outcome?
# ============================================================
# Component metrics hide system failures. Retrieval can be 85% accurate and
# still disappoint users if the intent router never sends the question there.

# FAQs the bot can ALSO serve through another feature, so routing there is fine
BOOKING_FAQS = {5, 6, 7, 8, 9, 10}               # reservations, party size, seating, events
MENU_FAQS = {11, 12, 13, 15, 16, 17, 18, 19, 27, 28}   # cuisine, dishes, diets, spice, kids, specials


def routing_fate(relevant, route):
    """
    What happens to an ANSWERABLE FAQ question given where the router sent it?

        ideal          sent to the FAQ search
        acceptable     sent to booking/menu, and that feature can serve this question
        wrong feature  sent to booking/menu but it cannot (user gets an irrelevant flow)
        dead end       complaint / small talk / out-of-scope / unsure: user is told
                       "I can only help with..." or asked to clarify
    """
    if route == "faq":
        return "ideal"
    if route == "booking" and set(relevant) & BOOKING_FAQS:
        return "acceptable"
    if route == "menu" and set(relevant) & MENU_FAQS:
        return "acceptable"
    if route in ("booking", "menu"):
        return "wrong feature"
    return "dead end"


def end_to_end_success(fate, retrieval_correct_and_answered):
    """Success = served by an acceptable feature, or FAQ search answered correctly."""
    return fate == "acceptable" or (fate == "ideal" and retrieval_correct_and_answered)


# ============================================================
# ANSWER / CLARIFY / REFUSE POLICIES (uses faq_retrieval.faq_decision, same as the app)
# ============================================================

@dataclass(frozen=True)
class DecisionCosts:
    """Assumed costs; the report also shows how the conclusion changes if they change."""
    wrong: float = 1.0         # confident wrong answer to an answerable question
    false_accept: float = 1.0  # confident answer to a question the FAQ cannot answer
    miss: float = 0.3          # refusing (or clarifying uselessly) when the FAQ could answer
    clarify: float = 0.3       # extra step for the user when we ask "did you mean ...?"


def result_hits(result):
    from faq_retrieval import Hit

    return [Hit(i, s) for i, s in result.top3]


def policy_action(result, min_cosine, min_margin):
    from faq_retrieval import faq_decision

    return faq_decision(result_hits(result), min_cosine, min_margin)


def policy_outcomes(results, min_cosine, min_margin, split=None, clarify_k=3):
    """Count what happens to each query under (min_cosine, min_margin)."""
    c = defaultdict(int)
    for r in results:
        if split is not None and r.q.split != split:
            continue
        action = policy_action(r, min_cosine, min_margin)
        if action == "answer":
            if not r.q.answerable:
                c["false_accept"] += 1
            else:
                c["correct_answer" if r.hit1 else "wrong_answer"] += 1
        elif action == "refuse":
            c["missed" if r.q.answerable else "correct_refusal"] += 1
        else:  # clarify
            if not r.q.answerable:
                c["clarify_unanswerable"] += 1
            else:
                options = {i + 1 for i, _ in r.top3[:clarify_k]}
                c["clarify_hit" if options & set(r.q.relevant) else "clarify_miss"] += 1
    return dict(c)


def policy_utility(outcomes, costs=DecisionCosts()):
    """Mean utility per query. A clarify that contains the right FAQ is worth 1 - clarify cost."""
    n = sum(outcomes.values())
    if not n:
        return 0.0
    g = outcomes.get
    total = (g("correct_answer", 0)
             - costs.wrong * g("wrong_answer", 0)
             - costs.false_accept * g("false_accept", 0)
             - costs.miss * g("missed", 0)
             + (1.0 - costs.clarify) * g("clarify_hit", 0)
             - costs.miss * g("clarify_miss", 0)
             - costs.clarify * g("clarify_unanswerable", 0))
    return total / n


def top_margin(result):
    """Gap between the best and second-best FAQ score."""
    return result.top3[0][1] - result.top3[1][1]


# ============================================================
# RETRIEVAL + LLM VERIFICATION POLICIES
# ============================================================

def needs_verification(result, floor):
    """Does this query reach the LLM? Below the floor retrieval refuses on its own (no API call)."""
    return result.top_score >= floor


def verified_outcome(result, verdict, floor, min_cosine, min_margin, clarify_k=3):
    """
    The outcome key (same names as policy_outcomes) for ONE query under
    'refuse below `floor`; otherwise let the verifier pick among the top candidates'.

    If the verifier was unavailable for this query, fall back to the retrieval-only policy
    (threshold + margin), exactly as the app does.
    """
    from answer_verifier import decide_with_verdict

    if not needs_verification(result, floor):
        action, chosen = "refuse", None
    else:
        fallback = policy_action(result, min_cosine, min_margin)
        action, chosen = decide_with_verdict(result_hits(result), verdict, fallback)
        if action == "answer" and chosen is None:   # fallback path: answer with retrieval's top hit
            chosen = result.ranked[0]

    if action == "answer":
        if not result.q.answerable:
            return "false_accept"
        return "correct_answer" if (chosen + 1) in result.q.relevant else "wrong_answer"
    if action == "refuse":
        return "missed" if result.q.answerable else "correct_refusal"
    if not result.q.answerable:   # clarify, from the fallback policy
        return "clarify_unanswerable"
    options = {i + 1 for i, _ in result.top3[:clarify_k]}
    return "clarify_hit" if options & set(result.q.relevant) else "clarify_miss"


def verified_outcomes(results, verdicts, floor, min_cosine, min_margin, split=None):
    """Counts of outcomes; `verdicts` maps query text -> Verdict (missing = not computed)."""
    counts = defaultdict(int)
    for r in results:
        if split is not None and r.q.split != split:
            continue
        counts[verified_outcome(r, verdicts.get(r.q.query), floor, min_cosine, min_margin)] += 1
    return dict(counts)


def verifier_diagnostics(results, verdicts, floor):
    """
    What the verifier does to queries retrieval would have answered at top-1:
        rescued     top-1 was wrong but the right FAQ was in the candidates and the verifier picked it
        kept        top-1 was right and the verifier kept it
        broke       top-1 was right but the verifier switched or refused (a regression)
        refused_unanswerable / answered_unanswerable   for questions the FAQ cannot answer
    """
    d = defaultdict(int)
    for r in results:
        v = verdicts.get(r.q.query)
        if not needs_verification(r, floor):
            continue
        d["called"] += 1
        if v is None or not v.available:
            d["unavailable"] += 1
            continue
        picked = r.ranked[v.choice - 1] + 1 if v.choice else None
        if not r.q.answerable:
            d["refused_unanswerable" if v.choice == 0 else "answered_unanswerable"] += 1
        elif r.hit1:
            d["kept" if picked in r.q.relevant else "broke"] += 1
        elif picked in r.q.relevant:
            d["rescued"] += 1
        else:
            d["still_wrong_or_refused"] += 1
    return dict(d)
