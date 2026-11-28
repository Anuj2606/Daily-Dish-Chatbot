"""
Experiment: fix the "dead end" routing failures.

    python scripts/experiment_routing.py

Systems compared
    v1            the classifier trained on data/intents_train.csv only
    v1 + override the same, plus "if the FAQ search is very confident, trust it"
    v2            classifier retrained with data/intents_train_extra.csv (more FAQ phrasings and hard negatives)
    v2 + override both fixes

Two things are measured on the same messages, because a fix can help one and hurt the other:
    BENEFIT  misroute rate on answerable FAQ questions: how often the router sends them to a
             dead end ("I can only help with...") or to a feature that cannot serve them
    HARM     hijack rate: complaints / small talk / off-topic messages routed to the FAQ

    objective = -(misroute rate + hijack rate)      (assumes a hijack is as bad as a misroute)

    "End-to-end success" (routing AND retrieval together) is reported too, but it is secondary:
    it counts "served by booking/menu" as automatic success while an FAQ-routed question only
    succeeds if retrieval then gets it right, so it penalises moving a question INTO the FAQ
    search even when that is the better route. (Found by comparing per-query outcomes; the
    first version of this experiment used success as its objective.)

The override threshold is chosen on DEV and reported on TEST.
Output: reports/routing_experiment.md
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    bootstrap_ci,
    end_to_end_success,
    load_faq_eval,
    routing_fate,
    run_faq_retriever,
)
from faq_loader import clean_text, load_faq_pairs  # noqa: E402
from faq_retrieval import FAQ_MIN_COSINE, DenseRetriever, faq_documents  # noqa: E402
from intent_classifier import (  # noqa: E402
    IntentClassifier,
    evaluate,
    fit_intent_model,
    load_dataset,
    load_datasets,
)
from routing import decide_route  # noqa: E402

TRAIN = ROOT / "data" / "intents_train.csv"
EXTRA = ROOT / "data" / "intents_train_extra.csv"
INTENT_TEST = ROOT / "data" / "intents_test.csv"
V1_MODEL = ROOT / "models" / "intent_clf.joblib"
REPORT = ROOT / "reports" / "routing_experiment.md"
OVERRIDES = [None] + [round(x, 3) for x in np.arange(0.45, 0.801, 0.025)]


def fate_route(route):
    """routing.py names -> eval_harness names."""
    return {"reservation": "booking", "clarify": "unsure"}.get(route, route)


def gather(retriever=None):
    """FAQ-search results for every message we need (computed once, reused by every system).
    `retriever` defaults to the baseline (MiniLM over question+answer text)."""
    if retriever is None:
        from sentence_transformers import SentenceTransformer

        pairs = load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))
        retriever = DenseRetriever(SentenceTransformer("all-MiniLM-L6-v2"), faq_documents(pairs, "qa"))

    faq_queries = load_faq_eval(ROOT / "data" / "eval_faq.csv")
    answerable = [r for r in run_faq_retriever(retriever, faq_queries, clean_text) if r.q.answerable]

    # messages that must NOT be answered from the FAQ
    harm = []
    texts, labels = load_dataset(INTENT_TEST)
    seen = Counter()
    for text, label in zip(texts, labels):
        if label in ("complaint", "smalltalk", "out_of_scope"):
            split = "dev" if seen[label] % 2 == 0 else "test"
            seen[label] += 1
            harm.append((text, label, split))
    for q in faq_queries:
        if q.kind == "offtopic":
            harm.append((q.query, "out_of_scope", q.split))
    harm_scores = [(t, l, s, retriever.scores(clean_text(t)).max()) for t, l, s in harm]
    return answerable, harm_scores


def evaluate_system(model, override, answerable, harm, split, min_cosine=FAQ_MIN_COSINE):
    successes, misroutes, fates = [], [], Counter()
    for r in answerable:
        if r.q.split != split:
            continue
        decision = decide_route(model.predict(r.q.query), r.top_score, override)
        fate = routing_fate(r.q.relevant, fate_route(decision.route))
        fates[fate] += 1
        misroutes.append(float(fate in ("dead end", "wrong feature")))
        successes.append(float(end_to_end_success(
            fate, bool(r.hit1) and r.top_score >= min_cosine)))
    hijacks = []
    for text, _, s, score in harm:
        if s != split:
            continue
        decision = decide_route(model.predict(text), score, override)
        hijacks.append(float(decision.route == "faq"))
    return {"success": successes, "misroute": misroutes, "hijack": hijacks, "fates": fates,
            "objective": -float(np.mean(misroutes) + np.mean(hijacks))}


def ci(values):
    m, lo, hi = bootstrap_ci(values)
    return f"{m:.2f} [{lo:.2f}–{hi:.2f}]"


def main():
    answerable, harm = gather()
    n_dev = sum(1 for r in answerable if r.q.split == "dev")
    n_test = len(answerable) - n_dev
    print(f"answerable FAQ queries: dev {n_dev}, test {n_test}; harm messages: "
          f"dev {sum(1 for h in harm if h[2] == 'dev')}, test {sum(1 for h in harm if h[2] == 'test')}")

    v1 = IntentClassifier.load(V1_MODEL)
    X, y = load_datasets(TRAIN, EXTRA)
    v2, info = fit_intent_model(X, y)
    print(f"v2 trained on {info['n_train']} messages: C={info['C']}, CV macro-F1={info['cv_macro_f1']:.3f}, "
          f"threshold={info['threshold']:.2f}")

    # classifier regression check on the (unchanged) intent test set
    Xt, yt = load_dataset(INTENT_TEST)
    clf_f1 = {name: evaluate(yt, m.pipeline.predict(Xt))["macro_f1"] for name, m in (("v1", v1), ("v2", v2))}

    results = {}
    for name, model in (("v1", v1), ("v2", v2)):
        for ov in OVERRIDES:
            results[(name, ov)] = {s: evaluate_system(model, ov, answerable, harm, s) for s in ("dev", "test")}

    # choose the override on DEV, per classifier: take the CENTRE of the plateau of best
    # objectives (one step away from the cliff on either side), not its edge
    best = {}
    for name in ("v1", "v2"):
        base = results[(name, None)]["dev"]["objective"]
        scores = {ov: results[(name, ov)]["dev"]["objective"] for ov in OVERRIDES if ov is not None}
        top = max(scores.values())
        plateau = sorted(ov for ov, v in scores.items() if v >= top - 1e-9)
        best[name] = plateau[len(plateau) // 2] if top > base + 1e-9 else None

    L = ["# Routing experiment: fixing dead ends", "",
         "Generated by `python scripts/experiment_routing.py`.", "",
         f"* Answerable FAQ queries: dev {n_dev}, test {n_test}. Harm messages (should not reach the FAQ): "
         f"dev {sum(1 for h in harm if h[2] == 'dev')}, test {sum(1 for h in harm if h[2] == 'test')}.",
         f"* v2 = classifier retrained with {EXTRA.name} ({len(load_dataset(EXTRA)[0])} extra FAQ phrasings).",
         "* misroute = an answerable FAQ question sent to a dead end or to a feature that cannot serve it; "
         "hijack = complaint / small talk / off-topic message routed to the FAQ; "
         "objective = -(misroute + hijack). Lower misroute and hijack are better.",
         "* success (secondary) = served by an acceptable feature or answered correctly; see the note in the "
         "script docstring for why it is not the objective.",
         "* **The test split was inspected during the Level 4 error analysis, so it is not a clean holdout. "
         "See the final holdout section.**", "",
         "## Classifier regression check (intent test set, 150 messages)", "",
         "| classifier | macro-F1 |", "|---|---|",
         f"| v1 (355 training messages) | {clf_f1['v1']:.3f} |",
         f"| v2 ({info['n_train']} training messages) | {clf_f1['v2']:.3f} |", "",
         "## Summary (override chosen on dev)", "",
         "| system | override | dev misroute | dev hijack | test misroute [95% CI] | test hijack | test objective | test success (secondary) |",
         "|---|---|---|---|---|---|---|---|"]
    for name in ("v1", "v2"):
        for ov in (None, best[name]) if best[name] is not None else (None,):
            r = results[(name, ov)]
            label = f"{name}" + (f" + override ≥{ov}" if ov is not None else "")
            L.append(f"| {label} | {'off' if ov is None else ov} | {np.mean(r['dev']['misroute']):.2f} | "
                     f"{np.mean(r['dev']['hijack']):.2f} | {ci(r['test']['misroute'])} | "
                     f"{np.mean(r['test']['hijack']):.2f} | {r['test']['objective']:.3f} | "
                     f"{np.mean(r['test']['success']):.2f} |")

    L += ["", "## Full sweep of the override threshold", "",
          "| classifier | override | dev misroute | dev hijack | dev objective | test misroute | test hijack | test objective |",
          "|---|---|---|---|---|---|---|---|"]
    for name in ("v1", "v2"):
        for ov in OVERRIDES:
            r = results[(name, ov)]
            L.append(f"| {name} | {'off' if ov is None else ov} | {np.mean(r['dev']['misroute']):.2f} | "
                     f"{np.mean(r['dev']['hijack']):.2f} | {r['dev']['objective']:.3f} | "
                     f"{np.mean(r['test']['misroute']):.2f} | {np.mean(r['test']['hijack']):.2f} | "
                     f"{r['test']['objective']:.3f} |")

    L += ["", "## Where do the answerable test queries end up?", "",
          "| system | ideal | acceptable | wrong feature | dead end |", "|---|---|---|---|---|"]
    for name in ("v1", "v2"):
        for ov in (None, best[name]) if best[name] is not None else (None,):
            f = results[(name, ov)]["test"]["fates"]
            tot = sum(f.values())
            L.append(f"| {name}{'' if ov is None else f' + override ≥{ov}'} | " +
                     " | ".join(f"{f.get(k, 0)} ({f.get(k, 0) / tot:.0%})"
                                for k in ("ideal", "acceptable", "wrong feature", "dead end")) + " |")

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:34]))
    print(f"\nchosen on dev: v1 override={best['v1']}, v2 override={best['v2']}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
