"""
Final check of the Hinglish alias change on a FRESH holdout.

    python scripts/holdout_aliases.py

Data: data/holdout2_faq.csv (62 answerable + 8 unanswerable FAQ questions, 22 Hinglish)
      data/holdout2_harm.csv (20 complaints / small talk / off-topic messages)
Written after the aliases and thresholds were frozen; max similarity to any other message,
including every alias, is below 0.60 (tests/test_faq_aliases.py enforces this).

Systems
    P  previous: one text per FAQ, answer threshold 0.43, routing override 0.525
    S  shipped : FAQ text + 5 aliases per FAQ, answer threshold FAQ_MIN_COSINE, override FAQ_OVERRIDE_COSINE

Ship criteria, fixed BEFORE this script was run
    1. Hinglish Hit@1: S better than P, paired 95% CI lower bound above 0
    2. Overall Hit@1: S at most 0.02 worse than P
    3. Hijack rate (non-FAQ messages sent to the FAQ): S at most 0.05 worse than P
    4. False-accept rate on unanswerable questions: S at most 0.10 worse than P
    5. Answer-or-refuse utility per query: S at least P
    6. Misroute rate (FAQ questions sent to a dead end / wrong feature): S at most 0.03 worse than P
Output: reports/alias_holdout.md
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    bootstrap_ci,
    decision_outcomes,
    end_to_end_success,
    faq_metrics,
    load_faq_eval,
    paired_bootstrap_diff,
    routing_fate,
    run_faq_retriever,
    utility,
)
from faq_loader import clean_text, load_faq_pairs  # noqa: E402
from faq_retrieval import FAQ_MIN_COSINE, build_faq_retriever, load_aliases  # noqa: E402
from intent_classifier import IntentClassifier, load_dataset  # noqa: E402
from routing import FAQ_OVERRIDE_COSINE, decide_route  # noqa: E402

REPORT = ROOT / "reports" / "alias_holdout.md"
PREV_MIN_COSINE, PREV_OVERRIDE = 0.43, 0.525


def ci(values):
    m, lo, hi = bootstrap_ci(values)
    return f"{m:.2f} [{lo:.2f}–{hi:.2f}]"


def evaluate(retriever, min_cosine, override, queries, harm_texts, intent_model):
    results = run_faq_retriever(retriever, queries, clean_text)
    out = decision_outcomes(results, min_cosine)
    n_unans = sum(1 for r in results if not r.q.answerable)
    misroute, success, fates = [], [], Counter()
    for r in results:
        if not r.q.answerable:
            continue
        d = decide_route(intent_model.predict(r.q.query), r.top_score, override)
        route = {"reservation": "booking", "clarify": "unsure"}.get(d.route, d.route)
        fate = routing_fate(r.q.relevant, route)
        fates[fate] += 1
        misroute.append(float(fate in ("dead end", "wrong feature")))
        success.append(float(end_to_end_success(fate, bool(r.hit1) and r.top_score >= min_cosine)))
    hijack = [float(decide_route(intent_model.predict(t),
                                 retriever.scores(clean_text(t)).max(), override).route == "faq")
              for t in harm_texts]
    return {"results": results, "outcomes": out, "utility": utility(out),
            "false_accept": out.get("false_accept", 0) / n_unans, "n_unans": n_unans,
            "misroute": misroute, "success": success, "hijack": hijack, "fates": fates}


def main():
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    pairs = load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))
    aliases = load_aliases(ROOT / "data" / "faq_aliases.csv")
    queries = load_faq_eval(ROOT / "data" / "holdout2_faq.csv")
    harm_texts, _ = load_dataset(ROOT / "data" / "holdout2_harm.csv")
    intent_model = IntentClassifier.load(ROOT / "models" / "intent_clf.joblib")

    prev_r = build_faq_retriever(encoder, pairs, None, use_faiss=False)
    ship_r = build_faq_retriever(encoder, pairs, aliases, use_faiss=False)
    systems = {
        "P previous (no aliases, 0.43, override 0.525)": (prev_r, PREV_MIN_COSINE, PREV_OVERRIDE),
        "aliases + previous thresholds (0.43, override 0.525)": (ship_r, PREV_MIN_COSINE, PREV_OVERRIDE),
        "**S shipped (aliases, 0.43, override off)**": (ship_r, FAQ_MIN_COSINE, FAQ_OVERRIDE_COSINE),
    }
    out = {name: evaluate(r, mc, ov, queries, harm_texts, intent_model) for name, (r, mc, ov) in systems.items()}
    P, S = out[list(out)[0]], out[list(out)[2]]

    def hit(res, kinds=None):
        return faq_metrics(res["results"], None, kinds)["hit1"]

    d_h, lo_h, hi_h, _ = paired_bootstrap_diff(hit(S, {"hinglish"}), hit(P, {"hinglish"}))
    d_all, lo_all, hi_all, _ = paired_bootstrap_diff(hit(S), hit(P))
    d_par, lo_par, hi_par, _ = paired_bootstrap_diff(hit(S, {"paraphrase"}), hit(P, {"paraphrase"}))
    checks = [
        ("1. Hinglish Hit@1 better, CI lower bound > 0", lo_h > 0, f"{d_h:+.2f} [{lo_h:+.2f}, {hi_h:+.2f}]"),
        ("2. overall Hit@1 not worse by more than 0.02", d_all >= -0.02, f"{d_all:+.2f} [{lo_all:+.2f}, {hi_all:+.2f}]"),
        ("3. hijack rate not worse by more than 0.05",
         np.mean(S["hijack"]) <= np.mean(P["hijack"]) + 0.05, f"{np.mean(S['hijack']):.2f} vs {np.mean(P['hijack']):.2f}"),
        ("4. false-accept rate not worse by more than 0.10",
         S["false_accept"] <= P["false_accept"] + 0.10, f"{S['false_accept']:.2f} vs {P['false_accept']:.2f} (n={S['n_unans']})"),
        ("5. answer-or-refuse utility not lower", S["utility"] >= P["utility"], f"{S['utility']:.3f} vs {P['utility']:.3f}"),
        ("6. misroute rate not worse by more than 0.03",
         np.mean(S["misroute"]) <= np.mean(P["misroute"]) + 0.03, f"{np.mean(S['misroute']):.2f} vs {np.mean(P['misroute']):.2f}"),
    ]
    verdict = "PASS" if all(ok for _, ok, _ in checks) else "FAIL"

    n_ans = sum(1 for q in queries if q.answerable)
    n_hing = sum(1 for q in queries if q.kind == "hinglish")
    L = ["# Alias change: final holdout check", "",
         f"Generated by `python scripts/holdout_aliases.py`. Fresh holdout: {n_ans} answerable FAQ questions "
         f"({n_hing} Hinglish), {S['n_unans']} unanswerable, {len(harm_texts)} non-FAQ messages. "
         "Written after the aliases and thresholds were frozen; never used for any decision.", "",
         "## Ship criteria (fixed before running)", "", "| criterion | result | verdict |", "|---|---|---|"]
    for name, ok, value in checks:
        L.append(f"| {name} | {value} | {'pass' if ok else '**FAIL**'} |")
    L += ["", f"**Verdict: {verdict}**", "", "## Results", "",
          "| system | Hit@1 [95% CI] | Hinglish Hit@1 | paraphrase Hit@1 | utility/query | false-accepts | misroute | hijack | end-to-end success |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, r in out.items():
        L.append(f"| {name} | {ci(hit(r))} | {np.mean(hit(r, {'hinglish'})):.2f} | {np.mean(hit(r, {'paraphrase'})):.2f} | "
                 f"{r['utility']:.3f} | {r['outcomes'].get('false_accept', 0)}/{r['n_unans']} | "
                 f"{np.mean(r['misroute']):.2f} | {np.mean(r['hijack']):.2f} "
                 f"({int(sum(r['hijack']))}/{len(r['hijack'])}) | {ci(r['success'])} |")
    L += ["", f"Paired Hit@1 difference S − P: overall {d_all:+.2f}, Hinglish {d_h:+.2f}, paraphrase {d_par:+.2f} "
          f"(95% CI {lo_par:+.2f} to {hi_par:+.2f}).", "",
          "## What the shipped system still gets wrong (answerable questions, top-1 wrong or refused)", "",
          "| question | kind | FAQ score | outcome |", "|---|---|---|---|"]
    for r in S["results"]:
        if r.q.answerable and (not r.hit1 or r.top_score < FAQ_MIN_COSINE):
            what = "wrong FAQ" if not r.hit1 else "refused (score below threshold)"
            L.append(f"| {r.q.query} | {r.q.kind} | {r.top_score:.2f} | {what} |")
    L += ["", "Unanswerable questions the shipped system answered anyway:", ""]
    fa = [r.q.query for r in S["results"] if not r.q.answerable and r.top_score >= FAQ_MIN_COSINE]
    L += [f"* {q}" for q in fa] or ["* none"]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:26]))
    print(f"\nVERDICT: {verdict}\nwrote {REPORT}")


if __name__ == "__main__":
    main()
