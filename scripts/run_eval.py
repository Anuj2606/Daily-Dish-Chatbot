"""
Run the evaluation harness and write reports/eval_report.md (+ eval_results.json).

    python scripts/run_eval.py                 # MiniLM + lexical baselines
    python scripts/run_eval.py --models all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5
    python scripts/run_eval.py --lexical-only  # no model download at all

Protocol
--------
  * every configuration is run on every query,
  * its abstain-threshold is chosen on the DEV split only,
  * the winner is picked by DEV utility,
  * TEST numbers (with bootstrap confidence intervals) are what we report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    FILTER_FIELDS,
    bootstrap_ci,
    choose_faq_threshold,
    decision_outcomes,
    end_to_end_success,
    evaluate_filter_parsing,
    evaluate_menu_ranking,
    faq_auroc,
    faq_metrics,
    load_faq_eval,
    load_filter_eval,
    load_menu_search_eval,
    paired_bootstrap_diff,
    routing_fate,
    run_faq_retriever,
    utility,
)
from faq_loader import clean_text, load_faq_pairs, split_question_answer  # noqa: E402
from faq_retrieval import (  # noqa: E402
    FAQ_MIN_COSINE,
    Bm25Retriever,
    DenseRetriever,
    LinearHybridRetriever,
    RrfHybridRetriever,
    TfidfRetriever,
    build_faq_retriever,
    faq_documents,
    load_aliases,
)
from intent_classifier import IntentClassifier  # noqa: E402
from routing import FAQ_OVERRIDE_COSINE, decide_route  # noqa: E402
from menu_search import load_menu, menu_item_text, parse_filters  # noqa: E402

FAQ_PDF = ROOT / "The-Daily-Dish-FAQ.pdf"
MENU_CSV = ROOT / "menu.csv"
REPORT = ROOT / "reports" / "eval_report.md"
RESULTS_JSON = ROOT / "reports" / "eval_results.json"

PRODUCTION = f"PRODUCTION (all-MiniLM-L6-v2, Q+A text + aliases, cosine>={FAQ_MIN_COSINE})"
PREVIOUS = "PREVIOUS production (all-MiniLM-L6-v2, Q+A text, cosine>=0.595 = the original L2<=0.9 rule)"
FIXED_THRESHOLDS = {PRODUCTION: FAQ_MIN_COSINE, PREVIOUS: 1 - 0.9 ** 2 / 2}   # not chosen per run

QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}


class CachingEncoder:
    """Memoise encode() so the same text is never embedded twice across configs."""

    def __init__(self, model):
        self.model, self.cache = model, {}

    def encode(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            for t, v in zip(missing, self.model.encode(missing)):
                self.cache[t] = v
        return np.array([self.cache[t] for t in texts])


def fmt_ci(values):
    m, lo, hi = bootstrap_ci(values)
    return f"{m:.2f} [{lo:.2f}–{hi:.2f}]"


def load_encoders(names):
    encoders = {}
    for name in names:
        try:
            from sentence_transformers import SentenceTransformer
            encoders[name] = CachingEncoder(SentenceTransformer(name))
            print(f"loaded {name}")
        except Exception as error:
            print(f"[skipped {name}] {type(error).__name__}: {str(error)[:120]}")
    return encoders


def build_faq_configs(pairs, encoders, aliases=None):
    """name -> retriever (+ whether its scores are usable for an abstain threshold)."""
    docs = {mode: faq_documents(pairs, mode) for mode in ("qa", "q")}
    configs = {}

    for mode in ("qa", "q"):
        configs[f"tfidf, {mode.upper()} text"] = (TfidfRetriever(docs[mode]), True)
        configs[f"bm25, {mode.upper()} text"] = (Bm25Retriever(docs[mode]), False)

    for name, enc in encoders.items():
        prefix = QUERY_PREFIX.get(name, "")
        short = name.split("/")[-1]
        dense = {m: DenseRetriever(enc, docs[m], query_prefix=prefix) for m in ("qa", "q")}
        for mode in ("qa", "q"):
            configs[f"{short}, {mode.upper()} text"] = (dense[mode], True)
        if aliases:
            configs[f"{short}, QA text + aliases"] = (
                build_faq_retriever(enc, pairs, aliases, use_faiss=False), True)
        tfidf_q = configs["tfidf, Q text"][0]
        configs[f"hybrid 0.7*{short} + 0.3*tfidf, Q text"] = (
            LinearHybridRetriever(dense["q"], tfidf_q, alpha=0.7), True)
        configs[f"RRF({short}, bm25), Q text"] = (
            RrfHybridRetriever([dense["q"], configs["bm25, Q text"][0]]), False)
    return configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all-MiniLM-L6-v2,paraphrase-multilingual-MiniLM-L12-v2,BAAI/bge-small-en-v1.5")
    ap.add_argument("--lexical-only", action="store_true")
    args = ap.parse_args()

    pairs = load_faq_pairs(str(FAQ_PDF))
    faq_questions = [split_question_answer(p)[0] for p in pairs]
    queries = load_faq_eval(ROOT / "data" / "eval_faq.csv")
    menu = load_menu(MENU_CSV)
    dish_names = menu["name"].tolist()
    menu_texts = [menu_item_text(r) for _, r in menu.iterrows()]

    encoders = {} if args.lexical_only else load_encoders([m for m in args.models.split(",") if m])
    aliases = load_aliases(ROOT / "data" / "faq_aliases.csv")
    configs = build_faq_configs(pairs, encoders, aliases)
    if "all-MiniLM-L6-v2, QA text + aliases" in configs:
        configs[PRODUCTION] = (configs["all-MiniLM-L6-v2, QA text + aliases"][0], True)
        configs[PREVIOUS] = (configs["all-MiniLM-L6-v2, QA text"][0], True)

    # ---------- run everything ----------
    runs = {name: run_faq_retriever(r, queries, clean_text) for name, (r, _) in configs.items()}
    rows = []
    for name, (_, usable) in configs.items():
        res = runs[name]
        t_dev, u_dev = choose_faq_threshold(res, "dev") if usable else (None, None)
        if name in FIXED_THRESHOLDS:
            t_dev = FIXED_THRESHOLDS[name]
            u_dev = utility(decision_outcomes(res, t_dev, "dev"))
        test_out = decision_outcomes(res, t_dev, "test") if usable else None
        rows.append({
            "name": name, "usable": usable, "threshold": t_dev, "dev_utility": u_dev,
            "dev": faq_metrics(res, "dev"), "test": faq_metrics(res, "test"),
            "dev_auroc": faq_auroc(res, "dev"), "test_auroc": faq_auroc(res, "test"),
            "test_outcomes": test_out,
            "test_utility": utility(test_out) if test_out else None,
        })

    # selection by DEV utility among configs with a usable threshold (excluding the fixed production row)
    candidates = [r for r in rows if r["usable"] and r["name"] not in FIXED_THRESHOLDS]
    selected = max(candidates, key=lambda r: r["dev_utility"])
    prod = next((r for r in rows if r["name"] == PRODUCTION), None)

    # ---------- menu ----------
    filter_eval = evaluate_filter_parsing(parse_filters, load_filter_eval(ROOT / "data" / "eval_menu_filters.csv"))
    menu_rows = load_menu_search_eval(ROOT / "data" / "eval_menu_search.csv")
    menu_configs = {"tfidf": TfidfRetriever(menu_texts), "bm25": Bm25Retriever(menu_texts)}
    for name, enc in encoders.items():
        short = name.split("/")[-1]
        dense = DenseRetriever(enc, menu_texts, query_prefix=QUERY_PREFIX.get(name, ""))
        menu_configs[short] = dense
        menu_configs[f"hybrid 0.7*{short} + 0.3*tfidf"] = LinearHybridRetriever(dense, menu_configs["tfidf"], 0.7)
    menu_results = {n: evaluate_menu_ranking(r, dish_names, menu_rows) for n, r in menu_configs.items()}

    # ---------- end-to-end: intent routing + FAQ search + threshold, as the app runs them ----------
    e2e = None
    app_key = PRODUCTION
    try:
        intent_model = IntentClassifier.load(ROOT / "models" / "intent_clf.joblib")
    except Exception as error:
        intent_model = None
        print(f"[skipped end-to-end] {error}")
    if intent_model and app_key in runs:
        from collections import Counter
        fates, per_query = Counter(), []
        for r in runs[app_key]:
            if not r.q.answerable:
                continue
            decision = decide_route(intent_model.predict(r.q.query), r.top_score, FAQ_OVERRIDE_COSINE)
            route = {"reservation": "booking", "clarify": "unsure"}.get(decision.route, decision.route)
            fate = routing_fate(r.q.relevant, route)
            answered_ok = bool(r.hit1) and r.top_score >= FAQ_MIN_COSINE
            per_query.append((r, route, fate, end_to_end_success(fate, answered_ok), answered_ok))
        e2e = {"n": len(per_query), "per_query": per_query,
               "fates": Counter(f for _, _, f, _, _ in per_query)}

    # ---------- report ----------
    L = []
    kinds = {}
    for q in queries:
        kinds.setdefault((q.split, q.kind), 0)
        kinds[(q.split, q.kind)] += 1
    L += ["# Evaluation report", "",
          "Generated by `python scripts/run_eval.py`. Protocol: thresholds and the winner are chosen on **dev**; "
          "**test** is what is reported. Intervals are 95% bootstrap confidence intervals over queries.", "",
          f"FAQ eval set: {len(queries)} queries ("
          + ", ".join(f"{s}/{k}: {n}" for (s, k), n in sorted(kinds.items())) + ").", ""]

    L += ["## 1. FAQ retrieval", "",
          "Utility per query: right answer +1, wrong answer -1, refusing an answerable query -0.3, "
          "answering an unanswerable query -1, correctly refusing 0.", "",
          "### 1a. Dev split (used to choose settings)", "",
          "| configuration | Hit@1 | MRR | AUROC | chosen threshold | dev utility |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -(r["dev_utility"] if r["dev_utility"] is not None else -9)):
        thr = f"{r['threshold']:.3f}" if r["threshold"] is not None else "n/a (rank-only)"
        util = f"{r['dev_utility']:.3f}" if r["dev_utility"] is not None else "n/a"
        L.append(f"| {r['name']} | {np.mean(r['dev']['hit1']):.2f} | {np.mean(r['dev']['mrr']):.2f} | "
                 f"{r['dev_auroc']:.2f} | {thr} | {util} |")

    L += ["", "### 1b. Test split (reported)", "",
          "| configuration | Hit@1 [95% CI] | Hit@3 | MRR | AUROC | correct / wrong / missed / false-accept / correct-refusal | utility |",
          "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -np.mean(r["test"]["hit1"])):
        o = r["test_outcomes"]
        outcome = (f"{o.get('correct_answer', 0)} / {o.get('wrong_answer', 0)} / {o.get('missed', 0)} / "
                   f"{o.get('false_accept', 0)} / {o.get('correct_refusal', 0)}") if o else "n/a"
        util = f"{r['test_utility']:.3f}" if r["test_utility"] is not None else "n/a"
        tag = " **← selected on dev**" if r is selected else ""
        L.append(f"| {r['name']}{tag} | {fmt_ci(r['test']['hit1'])} | {np.mean(r['test']['hit3']):.2f} | "
                 f"{np.mean(r['test']['mrr']):.2f} | {r['test_auroc']:.2f} | {outcome} | {util} |")

    if prod:
        d, lo, hi, p_le0 = paired_bootstrap_diff(selected["test"]["hit1"], prod["test"]["hit1"])
        du = selected["test_utility"] - prod["test_utility"]
        L += ["", "### 1c. Selected vs production (same test queries)", "",
              f"* Hit@1 difference: **{d:+.2f}** (95% CI {lo:+.2f} to {hi:+.2f}); "
              f"share of resamples where selected is not better: {p_le0:.3f}",
              f"* Utility per query: production {prod['test_utility']:.3f} -> selected {selected['test_utility']:.3f} "
              f"({du:+.3f})", ""]

    L += ["### 1d. Breakdown by query kind (test, Hit@1)", "",
          "| configuration | " + " | ".join(["exact", "paraphrase", "hinglish", "typo"]) + " |", "|---|---|---|---|---|"]
    for r in [x for x in (prod, selected) if x]:
        res = runs[r["name"]]
        cells = []
        for k in ("exact", "paraphrase", "hinglish", "typo"):
            m = faq_metrics(res, "test", {k})
            cells.append(f"{np.mean(m['hit1']):.2f} (n={m['n']})" if m["n"] else "-")
        L.append(f"| {r['name']} | " + " | ".join(cells) + " |")

    sel_res = runs[selected["name"]]
    thr = selected["threshold"]
    L += ["", f"### 1e. Mistakes of the selected configuration (test, threshold {thr:.3f})", "",
          "| query | kind | what happened | top match |", "|---|---|---|---|"]
    for r in sel_res:
        if r.q.split != "test":
            continue
        top = r.ranked[0]
        answered = r.top_score >= thr
        if r.q.answerable and answered and not r.hit1:
            what = f"wrong FAQ (expected #{'/'.join(map(str, sorted(r.q.relevant)))})"
        elif r.q.answerable and not answered:
            what = "refused (should answer)"
        elif not r.q.answerable and answered:
            what = "answered but nothing applies"
        else:
            continue
        L.append(f"| {r.q.query} | {r.q.kind} | {what} | #{top + 1} {faq_questions[top]} ({r.top_score:.2f}) |")

    # ---------- menu sections ----------
    n_filters = len(filter_eval["exact"])
    L += ["", "## 2. Menu filter parsing (regex, `parse_filters`)", "",
          f"{n_filters} queries. Exact-match rate (all six fields right): **{fmt_ci(filter_eval['exact'])}**", "",
          "| field | accuracy |", "|---|---|"]
    for f in FILTER_FIELDS:
        L.append(f"| {f} | {filter_eval['per_field'][f]:.2f} |")
    L += ["", "Failures:", "", "| query | expected | got |", "|---|---|---|"]
    for q, e, g in filter_eval["failures"]:
        L.append(f"| {q} | {e} | {g} |")

    L += ["", "## 3. Menu ranking (semantic queries, no hard filters)", "",
          f"{len(menu_rows)} queries with hand-labelled relevant dishes. No dev/test split (nothing is tuned here).", "",
          "| retriever | Hit@1 | Recall@3 | MRR | nDCG@5 |", "|---|---|---|---|---|"]
    for name, m in sorted(menu_results.items(), key=lambda kv: -np.mean(kv[1]["mrr"])):
        L.append(f"| {name} | {fmt_ci(m['hit1'])} | {np.mean(m['recall']):.2f} | {np.mean(m['mrr']):.2f} | {np.mean(m['ndcg']):.2f} |")
    best_menu = max(menu_results, key=lambda n: np.mean(menu_results[n]["mrr"]))
    L += ["", f"Queries where the best retriever ({best_menu}) misses at rank 1:", "",
          "| query | it returned | relevant |", "|---|---|---|"]
    for q, got, rel in menu_results[best_menu]["misses"]:
        L.append(f"| {q} | {', '.join(got)} | {', '.join(rel)} |")

    if e2e:
        n = e2e["n"]
        L += ["", "## 4. End-to-end: intent router + FAQ search (as the app runs them)", "",
              f"The {n} answerable FAQ queries, sent through the intent classifier and then the production FAQ "
              f"retrieval (MiniLM, Q+A text, cosine >= {FAQ_MIN_COSINE}), using the same routing function as the app "
              f"(classifier + FAQ override >= {FAQ_OVERRIDE_COSINE}). The override threshold was chosen on the dev half "
              "of these queries, so treat this section as optimistic; see reports/routing_holdout.md for a clean check.", "",
              "| where the router sent the question | queries | share |", "|---|---|---|"]
        for fate in ("ideal", "acceptable", "wrong feature", "dead end"):
            c = e2e["fates"].get(fate, 0)
            L.append(f"| {fate} | {c} | {c / n:.0%} |")
        success = [float(ok) for _, _, _, ok, _ in e2e["per_query"]]
        ideal = [float(a) for _, _, f, _, a in e2e["per_query"] if f == "ideal"]
        L += ["",
              f"* Retrieval alone, **given** the question reached the FAQ search: {fmt_ci(ideal)} answered correctly.",
              f"* **End-to-end success** (served by an acceptable feature, or FAQ answered correctly): "
              f"**{fmt_ci(success)}**",
              "* 'acceptable' assumes the booking/menu feature serves that question well (e.g. 'How can I make a "
              "reservation?' starting a booking); that assumption is not measured here.", "",
              "Questions that hit a dead end or the wrong feature:", "",
              "| query | kind | routed to | outcome |", "|---|---|---|---|"]
        for r, route, fate, _, _ in e2e["per_query"]:
            if fate in ("dead end", "wrong feature"):
                L.append(f"| {r.q.query} | {r.q.kind} | {route} | {fate} |")

    L += ["", "## 5. Caveats", "",
          "* All queries were written by the same person/model that built the FAQ, so they share its style. "
          "Real users will be harder. Replace/extend `data/eval_faq.csv` with real logged questions.",
          "* The test split has few queries; read the confidence intervals, not just the means.",
          "* The selected configuration was chosen on dev, so dev numbers are optimistic; only test is unbiased.",
          "* Unanswerable queries are a sample of what users might ask, not a complete list."]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- machine-readable snapshot ----------
    snapshot = {
        "selected": selected["name"], "selected_threshold": selected["threshold"],
        "faq": {r["name"]: {
            "test_hit1": float(np.mean(r["test"]["hit1"])), "test_mrr": float(np.mean(r["test"]["mrr"])),
            "test_auroc": r["test_auroc"], "test_utility": r["test_utility"],
            "threshold": r["threshold"]} for r in rows},
        "menu_filters_exact": float(np.mean(filter_eval["exact"])),
        "end_to_end_success": float(np.mean([ok for _, _, _, ok, _ in e2e["per_query"]])) if e2e else None,
        "routing_fates": dict(e2e["fates"]) if e2e else None,
        "menu_ranking_mrr": {n: float(np.mean(m["mrr"])) for n, m in menu_results.items()},
    }
    RESULTS_JSON.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    print("\n".join(L[:60]))
    print(f"\nselected on dev: {selected['name']} (threshold {selected['threshold']:.3f})")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
