"""
Evaluate LLM answer verification against the current retrieval-only policy.

Needs ANTHROPIC_API_KEY (calls the Claude API; each distinct question is billed once, verdicts are
cached under .cache/verifier/ so re-runs are free).

    python scripts/eval_verifier.py --dev --limit 8     # smoke test: 8 queries, a few cents
    python scripts/eval_verifier.py --dev               # compare policies on the inspected sets
    python scripts/eval_verifier.py --final             # ONE run on the fresh holdout (holdout4)
    options: --model claude-haiku-5-5   try a cheaper/faster model  (default claude-opus-5-5)
             --workers 4                parallel requests

Policies (all start from the same retrieval: MiniLM + aliases, top 3 FAQs)
    P0  current   : answer if score >= 0.43 and margin >= 0.06; ask "did you mean" if margin is small; else refuse
    V43 verify    : below 0.43 refuse (no API call); otherwise the verifier picks among the top 3, or "none"
    V30 verify    : same with floor 0.30 (more questions reach the verifier; costs more calls)

The floor is chosen on the DEV pool (every inspected set pooled); the final check is a fresh holdout.

PROTOCOL: the prompt (answer_verifier.PROMPT_VERSION "v1") was frozen before any API call.
If you change the prompt, bump PROMPT_VERSION, re-run --dev, and write a NEW fresh holdout; the
current holdout4 stops being unbiased the moment its results influence the prompt.

Ship criteria for --final, fixed BEFORE any API call was made (S = the dev-chosen verifier policy, P = P0)
    1. Utility per query: S better than P by at least +0.03, paired 95% CI lower bound above 0
    2. Confidently wrong answers (wrong answers + false accepts): S at most 60% of P
    3. Direct correct answers: S at least P's (P needs a tap on "did you mean" for its clarify hits)
    4. Verifier unavailable (error, refusal, bad output) on at most 2% of the queries it was asked about
    5. Regression guard: of the questions retrieval answered correctly at top-1, the verifier keeps at least 90%
Latency (p50/p95) and token cost are reported, not gated.
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from answer_verifier import (  # noqa: E402
    DEFAULT_MODEL,
    PROMPT_VERSION,
    AnswerVerifier,
    Candidate,
)
from eval_harness import (  # noqa: E402
    DecisionCosts,
    bootstrap_ci,
    load_faq_eval,
    needs_verification,
    paired_bootstrap_diff,
    policy_outcomes,
    policy_utility,
    run_faq_retriever,
    verified_outcome,
    verified_outcomes,
    verifier_diagnostics,
)
from faq_loader import clean_text, load_faq_pairs, split_question_answer  # noqa: E402
from faq_retrieval import (  # noqa: E402
    FAQ_CLARIFY_K,
    FAQ_MIN_COSINE,
    FAQ_MIN_MARGIN,
    build_faq_retriever,
    load_aliases,
)

DEV_SETS = ("eval_faq", "holdout_faq", "holdout2_faq", "holdout3_faq")
FINAL_SET = "holdout4_faq"
FLOORS = {"V43": 0.43, "V30": 0.30}
# USD per million tokens (input, output), from the API reference snapshot; update if prices change
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def candidates_for(result, faq_pairs):
    """The top-K retrieved FAQs as verifier candidates (question + answer text)."""
    out = []
    for idx, _ in result.top3[:FAQ_CLARIFY_K]:
        q, a = split_question_answer(faq_pairs[idx])
        out.append(Candidate(q, a))
    return out


def compute_verdicts(verifier, results, faq_pairs, min_floor, workers=4):
    """Ask the verifier about every query that reaches it under the lowest floor. -> {query: Verdict}"""
    todo = [r for r in results if needs_verification(r, min_floor)]

    def one(r):
        return r.q.query, verifier.verify(r.q.query, candidates_for(r, faq_pairs))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, todo))


def per_query_utility(results, verdicts, floor, costs):
    return np.array([
        policy_utility({verified_outcome(r, verdicts.get(r.q.query), floor, FAQ_MIN_COSINE, FAQ_MIN_MARGIN): 1}, costs)
        for r in results])


def baseline_utility(results, costs):
    return np.array([
        policy_utility(policy_outcomes([r], FAQ_MIN_COSINE, FAQ_MIN_MARGIN), costs) for r in results])


def usage_cost(verdicts, model):
    fresh = [v for v in verdicts.values() if v.available and not v.cached]
    tin, tout = sum(v.input_tokens for v in fresh), sum(v.output_tokens for v in fresh)
    price = PRICES.get(model)
    return tin, tout, (tin * price[0] + tout * price[1]) / 1e6 if price else float("nan")


def latency_stats(verdicts):
    lat = [v.latency_s for v in verdicts.values() if v.available and not v.cached and v.latency_s > 0]
    return (float(np.percentile(lat, 50)), float(np.percentile(lat, 95))) if lat else (float("nan"), float("nan"))


def load_results(names, faq_pairs, encoder_model, limit=None):
    retriever = build_faq_retriever(encoder_model, faq_pairs, load_aliases(ROOT / "data" / "faq_aliases.csv"),
                                    use_faiss=False)
    queries = [q for n in names for q in load_faq_eval(ROOT / "data" / f"{n}.csv")]
    if limit:
        # a balanced smoke-test sample: alternate answerable / unanswerable
        ans = [q for q in queries if q.answerable][: limit // 2 + limit % 2]
        non = [q for q in queries if not q.answerable][: limit // 2]
        queries = ans + non
    return run_faq_retriever(retriever, queries, clean_text)


def counts_line(o):
    keys = ("correct_answer", "wrong_answer", "false_accept", "missed", "correct_refusal",
            "clarify_hit", "clarify_miss", "clarify_unanswerable")
    return " / ".join(str(o.get(k, 0)) for k in keys)


COUNT_HEADER = "correct / wrong / false-accept / missed / correct-refusal / clarify-hit / clarify-miss / clarify-unans"


def report_dev(results, verdicts, model, costs=DecisionCosts()):
    L = ["# LLM verification: development comparison", "",
         f"Generated by `python scripts/eval_verifier.py --dev`. Model `{model}`, prompt version {PROMPT_VERSION}. "
         f"Pooled inspected sets: {len(results)} queries "
         f"({sum(r.q.answerable for r in results)} answerable, {sum(not r.q.answerable for r in results)} unanswerable). "
         "These sets were all inspected before, so this is for CHOOSING the floor, not for the final claim.", "",
         "## Policies", "", f"| policy | utility/query | {COUNT_HEADER} | queries sent to the API |", "|---|---|---|---|"]
    base = policy_outcomes(results, FAQ_MIN_COSINE, FAQ_MIN_MARGIN)
    L.append(f"| P0 current (retrieval only) | {policy_utility(base, costs):.3f} | {counts_line(base)} | 0% |")
    util = {}
    for name, floor in FLOORS.items():
        o = verified_outcomes(results, verdicts, floor, FAQ_MIN_COSINE, FAQ_MIN_MARGIN)
        util[name] = policy_utility(o, costs)
        called = sum(needs_verification(r, floor) for r in results) / len(results)
        L.append(f"| {name} verify, floor {floor} | {util[name]:.3f} | {counts_line(o)} | {called:.0%} |")

    best = max(util, key=util.get)
    L += ["", f"Best on the dev pool: **{best}** (floor {FLOORS[best]}).", ""]
    d, lo, hi, _ = paired_bootstrap_diff(per_query_utility(results, verdicts, FLOORS[best], costs),
                                         baseline_utility(results, costs))
    L += [f"Utility per query, {best} minus P0 (paired bootstrap): **{d:+.3f}** (95% CI {lo:+.3f} to {hi:+.3f}).", "",
          "## What the verifier does", "", "| | " + " | ".join(FLOORS) + " |", "|---|" + "---|" * len(FLOORS)]
    diag = {n: verifier_diagnostics(results, verdicts, f) for n, f in FLOORS.items()}
    for key, label in (("called", "questions sent to the verifier"), ("rescued", "rescued (top-1 wrong, verifier picked the right FAQ)"),
                       ("kept", "kept (top-1 right, verifier agreed)"), ("broke", "broke (top-1 right, verifier switched or refused)"),
                       ("still_wrong_or_refused", "answerable, still not answered correctly"),
                       ("refused_unanswerable", "unanswerable: correctly refused"),
                       ("answered_unanswerable", "unanswerable: answered anyway"), ("unavailable", "verifier unavailable")):
        L.append(f"| {label} | " + " | ".join(str(diag[n].get(key, 0)) for n in FLOORS) + " |")

    L += ["", f"## Breakdown by kind for {best}", "", "| kind | queries | P0 utility | verifier utility |", "|---|---|---|---|"]
    for kind in ("exact", "paraphrase", "hinglish", "typo", "unanswerable", "offtopic"):
        sub = [r for r in results if r.q.kind == kind]
        if sub:
            L.append(f"| {kind} | {len(sub)} | {policy_utility(policy_outcomes(sub, FAQ_MIN_COSINE, FAQ_MIN_MARGIN), costs):.3f} | "
                     f"{policy_utility(verified_outcomes(sub, verdicts, FLOORS[best], FAQ_MIN_COSINE, FAQ_MIN_MARGIN), costs):.3f} |")

    tin, tout, usd = usage_cost(verdicts, model)
    p50, p95 = latency_stats(verdicts)
    L += ["", "## Cost and latency (fresh API calls in this run; cached verdicts are free)", "",
          f"* input tokens {tin:,}, output tokens {tout:,}, about ${usd:.2f}" if np.isfinite(usd) else f"* input tokens {tin:,}, output tokens {tout:,}",
          f"* latency per call: p50 {p50:.1f}s, p95 {p95:.1f}s" if np.isfinite(p50) else "* latency: all verdicts came from the cache",
          f"* per-question cost at this size is roughly ${usd / max(len(verdicts), 1):.4f}" if np.isfinite(usd) and usd else ""]

    L += ["", "## Verifier mistakes (answerable questions where it did not give the right FAQ, floor "
          f"{FLOORS[best]})", "", "| question | kind | verifier said | its reason |", "|---|---|---|---|"]
    for r in results:
        v = verdicts.get(r.q.query)
        if v and v.available and needs_verification(r, FLOORS[best]) and r.q.answerable:
            picked = r.ranked[v.choice - 1] + 1 if v.choice else None
            if picked not in r.q.relevant:
                L.append(f"| {r.q.query} | {r.q.kind} | {'none' if not picked else f'FAQ #{picked}'} | {v.reason} |")
    L += ["", "## False accepts that remain (unanswerable questions the verifier let through)", "",
          "| question | verifier picked | its reason |", "|---|---|---|"]
    for r in results:
        v = verdicts.get(r.q.query)
        if v and v.available and needs_verification(r, FLOORS[best]) and not r.q.answerable and v.choice:
            L.append(f"| {r.q.query} | FAQ #{r.ranked[v.choice - 1] + 1} | {v.reason} |")
    return "\n".join(L) + "\n", best


def report_final(results, verdicts, floor, model, costs=DecisionCosts()):
    P = policy_outcomes(results, FAQ_MIN_COSINE, FAQ_MIN_MARGIN)
    S = verified_outcomes(results, verdicts, floor, FAQ_MIN_COSINE, FAQ_MIN_MARGIN)
    uS, uP = per_query_utility(results, verdicts, floor, costs), baseline_utility(results, costs)
    d, lo, hi, _ = paired_bootstrap_diff(uS, uP)
    g = lambda o, k: o.get(k, 0)  # noqa: E731
    bad = lambda o: g(o, "wrong_answer") + g(o, "false_accept")  # noqa: E731
    diag = verifier_diagnostics(results, verdicts, floor)
    called, unavailable = diag.get("called", 0), diag.get("unavailable", 0)
    kept, broke = diag.get("kept", 0), diag.get("broke", 0)
    checks = [
        ("1. utility per query better by >= 0.03, CI lower bound > 0", d >= 0.03 and lo > 0,
         f"{uP.mean():.3f} -> {uS.mean():.3f} ({d:+.3f}, 95% CI {lo:+.3f} to {hi:+.3f})"),
        ("2. confidently wrong answers <= 60% of P0's", bad(S) <= 0.6 * bad(P), f"{bad(P)} -> {bad(S)}"),
        ("3. direct correct answers >= P0's", g(S, "correct_answer") >= g(P, "correct_answer"),
         f"{g(P, 'correct_answer')} -> {g(S, 'correct_answer')}"),
        ("4. verifier unavailable on <= 2% of the queries it was asked about",
         called > 0 and unavailable / called <= 0.02, f"{unavailable}/{called}"),
        ("5. verifier keeps >= 90% of the correct top-1 answers", (kept + broke) > 0 and kept / (kept + broke) >= 0.90,
         f"{kept}/{kept + broke}"),
    ]
    verdict = "PASS" if all(ok for _, ok, _ in checks) else "FAIL"
    p50, p95 = latency_stats(verdicts)
    tin, tout, usd = usage_cost(verdicts, model)
    L = ["# LLM verification: final holdout check", "",
         f"Generated by `python scripts/eval_verifier.py --final`. Model `{model}`, prompt version {PROMPT_VERSION}, floor {floor}. "
         f"Fresh holdout: {sum(r.q.answerable for r in results)} answerable and {sum(not r.q.answerable for r in results)} unanswerable questions, "
         "written before any API call.", "",
         "## Ship criteria (fixed before running)", "", "| criterion | result | verdict |", "|---|---|---|"]
    L += [f"| {n} | {v} | {'pass' if ok else '**FAIL**'} |" for n, ok, v in checks]
    L += ["", f"**Verdict: {verdict}**", "", f"| outcome | P0 current | verifier (floor {floor}) |", "|---|---|---|"]
    for k in ("correct_answer", "wrong_answer", "false_accept", "missed", "correct_refusal",
              "clarify_hit", "clarify_miss", "clarify_unanswerable"):
        L.append(f"| {k.replace('_', ' ')} | {g(P, k)} | {g(S, k)} |")
    m, mlo, mhi = bootstrap_ci(uS)
    L += ["", f"Utility per query with the verifier: {m:.3f} (95% CI {mlo:.3f}–{mhi:.3f}); P0 {uP.mean():.3f}.", "",
          f"Verifier diagnostics: {diag}", "",
          f"Latency per fresh call: p50 {p50:.1f}s, p95 {p95:.1f}s. Tokens: {tin:,} in / {tout:,} out"
          + (f" (about ${usd:.2f})." if np.isfinite(usd) else "."), ""]
    return "\n".join(L) + "\n", verdict


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--final", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="smoke test on a small balanced sample")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. This evaluation calls the Claude API (about a few dollars for the "
                 "full pool). Export your key and re-run; nothing is mocked here on purpose.")
    import anthropic
    from sentence_transformers import SentenceTransformer

    pairs = load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    verifier = AnswerVerifier(anthropic.Anthropic(max_retries=2, timeout=60.0), model=args.model)

    if args.dev:
        results = load_results(DEV_SETS, pairs, encoder, args.limit)
        verdicts = compute_verdicts(verifier, results, pairs, min(FLOORS.values()), args.workers)
        text, best = report_dev(results, verdicts, args.model)
        out = ROOT / "reports" / ("verifier_experiment.md" if not args.limit else "verifier_smoke.md")
        out.write_text(text, encoding="utf-8")
        print(text)
        print(f"best floor on dev: {best} ({FLOORS[best]}); wrote {out}")
    else:
        if args.limit:
            sys.exit("--limit is for --dev smoke tests only; the final check must use the whole holdout.")
        if not (ROOT / "data" / f"{FINAL_SET}.csv").exists():
            sys.exit(f"data/{FINAL_SET}.csv is missing")
        floor_name = os.environ.get("VERIFIER_FLOOR", "")
        if floor_name not in FLOORS:
            sys.exit(f"Set VERIFIER_FLOOR to the floor chosen on dev ({' or '.join(FLOORS)}) before the final run, "
                     "e.g. VERIFIER_FLOOR=V43 python scripts/eval_verifier.py --final")
        results = load_results((FINAL_SET,), pairs, encoder)
        verdicts = compute_verdicts(verifier, results, pairs, FLOORS[floor_name], args.workers)
        text, verdict = report_final(results, verdicts, FLOORS[floor_name], args.model)
        (ROOT / "reports" / "verifier_holdout.md").write_text(text, encoding="utf-8")
        print(text)
        print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
