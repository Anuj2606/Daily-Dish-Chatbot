"""
Experiment: can aliases, a lexical hybrid, or a cross-encoder reranker improve retrieval over the knowledge base?

    python scripts/experiment_retrieval.py            # DEV only: compare systems, choose one
    python scripts/experiment_retrieval.py --final    # run ONCE: baseline vs the chosen system on the fresh holdout

Systems
    A  baseline        dense retrieval, FAQ aliases only (what phase 1 shipped)
    B  + doc aliases   adds data/kb_aliases.csv (Hinglish / paraphrase phrasings for every document chunk)
    C  B + tf-idf      0.7 * dense + 0.3 * tf-idf, max-pooled
    D  B + bm25        reciprocal-rank fusion of dense and BM25, max-pooled
    E  B + rerank      top 10 from B, re-ordered by a cross-encoder (ms-marco-MiniLM-L-6-v2)
    F  C + rerank      top 10 from C, re-ordered by the same cross-encoder

DEV = data/kb_gold.csv (dev + test pooled: both halves were inspected during the chunking experiment, so this is
development data, not a test).  FRESH HOLDOUT = data/kb_holdout.csv, written before any system B-F existed and
never used for a decision.

Selection rule (fixed before running): among B-F choose the highest dev Recall@3; ties within 0.01 go to the simpler,
faster system (order B < C < D < E < F).

Ship criteria for the chosen system S against A on the fresh holdout (fixed before running; the verdict is reported either way):
    1. Hinglish Recall@3 improves, 95% CI lower bound of the paired difference > 0
    2. overall Recall@3 does not get worse: paired difference >= 0
    3. English Recall@3 not worse by more than 0.05
    4. MRR not worse by more than 0.02
    5. median search latency <= 200 ms per query
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import knowledge_base as kb  # noqa: E402
from eval_harness import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from faq_loader import load_faq_pairs  # noqa: E402
from faq_retrieval import load_aliases  # noqa: E402
from kb_eval import evaluate, load_gold  # noqa: E402

REPORT_DEV = ROOT / "reports" / "kb_retrieval_dev.md"
REPORT_FINAL = ROOT / "reports" / "kb_retrieval_final.md"
ORDER = ["B", "C", "D", "E", "F"]          # simplest / fastest first (tie-break)
NAMES = {
    "A": "A baseline (dense, FAQ aliases only)",
    "B": "B + document aliases",
    "C": "C = B + tf-idf hybrid",
    "D": "D = B + BM25 fusion",
    "E": "E = B + cross-encoder rerank",
    "F": "F = C + cross-encoder rerank",
}


def build_systems(encoder, scorer, chunks, faq_aliases, chunk_aliases):
    def dense(**kw):
        return kb.build_kb_retriever(encoder, chunks, faq_aliases, use_faiss=False, **kw)

    a = dense()
    b = dense(chunk_aliases=chunk_aliases)
    c = dense(chunk_aliases=chunk_aliases, lexical="tfidf")
    d = dense(chunk_aliases=chunk_aliases, lexical="bm25")
    return {
        "A": a, "B": b, "C": c, "D": d,
        "E": kb.RerankedRetriever(b, scorer, chunks, 10),
        "F": kb.RerankedRetriever(c, scorer, chunks, 10),
    }


def latency_ms(retriever, questions, repeats=3):
    times = []
    for q in questions:
        best = 1e9
        for _ in range(repeats):
            t = time.perf_counter()
            retriever.search(q, 3)
            best = min(best, time.perf_counter() - t)
        times.append(best * 1000)
    return float(np.median(times))


def top_score_auroc(retriever, chunks, gold):
    """Can the top-1 score tell answerable from unanswerable questions? (first-stage cosine where available)"""
    from sklearn.metrics import roc_auc_score

    scores, labels = [], []
    for g in gold:
        hit = retriever.search(g.question, 1)[0]
        scores.append(getattr(hit, "first_stage_score", hit.score))
        labels.append(int(g.answerable))
    return float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else float("nan")


def metric_vectors(result):
    return {k: np.asarray(v) for k, v in result.items() if k in ("recall@1", "recall@3", "recall@5", "rr")}


def by_language(result, lang):
    mask = np.array([g.language == lang for g in result["questions"]])
    return {k: v[mask] for k, v in metric_vectors(result).items()}


def row(name, result, chunks_gold, retriever, chunks, mark=""):
    m = metric_vectors(result)
    en, hi = by_language(result, "en"), by_language(result, "hinglish")
    r3, lo, up = bootstrap_ci(m["recall@3"])
    return (f"| {name}{mark} | {m['recall@1'].mean():.2f} | {r3:.2f} [{lo:.2f}–{up:.2f}] | {m['recall@5'].mean():.2f} | "
            f"{m['rr'].mean():.2f} | {en['recall@3'].mean():.2f} (n={len(en['recall@3'])}) | "
            f"{hi['recall@3'].mean():.2f} (n={len(hi['recall@3'])}) | {top_score_auroc(retriever, chunks, chunks_gold):.2f} | "
            f"{latency_ms(retriever, [g.question for g in chunks_gold if g.answerable][:20]):.0f} |")


HEADER = ["| system | Recall@1 | Recall@3 [95% CI] | Recall@5 | MRR | English R@3 | Hinglish R@3 | answerable-vs-not AUROC | ms/query |",
          "|---|---|---|---|---|---|---|---|---|"]


def main():
    from sentence_transformers import SentenceTransformer

    final = "--final" in sys.argv
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    scorer = kb.cross_encoder_scorer()
    chunks = kb.build_chunks(faq_pairs=load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf")))
    systems = build_systems(encoder, scorer, chunks, load_aliases(ROOT / "data" / "faq_aliases.csv"),
                            kb.load_chunk_aliases(ROOT / "data" / "kb_aliases.csv"))

    dev_gold = load_gold(ROOT / "data" / "kb_gold.csv")
    dev = {k: evaluate(r, chunks, dev_gold) for k, r in systems.items()}
    best = max(float(np.mean(dev[k]["recall@3"])) for k in ORDER)
    chosen = next(k for k in ORDER if float(np.mean(dev[k]["recall@3"])) >= best - 0.01)

    lines = ["# Retrieval experiment (dev)", "",
             "Generated by `python scripts/experiment_retrieval.py`. DEV = `data/kb_gold.csv` (both halves, already inspected earlier): "
             f"{len(dev['A']['questions'])} answerable questions plus {sum(not g.answerable for g in dev_gold)} unanswerable. "
             "Selection rule (fixed beforehand): highest Recall@3 among B-F; ties within 0.01 go to the simpler / faster system.", "",
             *HEADER]
    for k in ["A"] + ORDER:
        lines.append(row(NAMES[k], dev[k], dev_gold, systems[k], chunks, " **← chosen**" if k == chosen else ""))

    lines += ["", "## Paired differences against A (dev, Recall@3)", "", "| system | all | English | Hinglish |", "|---|---|---|---|"]
    for k in ORDER:
        cells = []
        for part in (None, "en", "hinglish"):
            a = dev["A"]["recall@3"] if part is None else by_language(dev["A"], part)["recall@3"]
            b = dev[k]["recall@3"] if part is None else by_language(dev[k], part)["recall@3"]
            d, lo, up, _ = paired_bootstrap_diff(b, a)
            cells.append(f"{d:+.2f} [{lo:+.2f}, {up:+.2f}]")
        lines.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
    lines += ["", f"Chosen on dev: **{NAMES[chosen]}**."]
    REPORT_DEV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if not final:
        print("\n(dev only: run with --final to evaluate on the fresh holdout, once)")
        return

    hold = load_gold(ROOT / "data" / "kb_holdout.csv")
    res = {k: evaluate(systems[k], chunks, hold) for k in ("A", chosen)}
    a, s = res["A"], res[chosen]
    d_all = paired_bootstrap_diff(s["recall@3"], a["recall@3"])
    d_hi = paired_bootstrap_diff(by_language(s, "hinglish")["recall@3"], by_language(a, "hinglish")["recall@3"])
    d_en = paired_bootstrap_diff(by_language(s, "en")["recall@3"], by_language(a, "en")["recall@3"])
    d_rr = paired_bootstrap_diff(s["rr"], a["rr"])
    lat = latency_ms(systems[chosen], [g.question for g in hold if g.answerable])

    criteria = [
        ("1. Hinglish Recall@3 improves, CI lower bound > 0", f"{d_hi[0]:+.2f} [{d_hi[1]:+.2f}, {d_hi[2]:+.2f}]", d_hi[1] > 0),
        ("2. overall Recall@3 not worse", f"{d_all[0]:+.2f} [{d_all[1]:+.2f}, {d_all[2]:+.2f}]", d_all[0] >= 0),
        ("3. English Recall@3 not worse by more than 0.05", f"{d_en[0]:+.2f} [{d_en[1]:+.2f}, {d_en[2]:+.2f}]", d_en[0] >= -0.05),
        ("4. MRR not worse by more than 0.02", f"{d_rr[0]:+.3f} [{d_rr[1]:+.3f}, {d_rr[2]:+.3f}]", d_rr[0] >= -0.02),
        ("5. median latency <= 200 ms/query", f"{lat:.0f} ms", lat <= 200),
    ]
    out = ["# Retrieval: final holdout check", "",
           f"Generated by `python scripts/experiment_retrieval.py --final`. Fresh holdout `data/kb_holdout.csv`: "
           f"{len(a['questions'])} answerable ({sum(g.language == 'hinglish' for g in a['questions'])} Hinglish) + "
           f"{sum(not g.answerable for g in hold)} unanswerable questions, written before systems B-F existed and never used for a decision. "
           f"Questions were written by the project author (biased).", "",
           f"Chosen on dev: **{NAMES[chosen]}**. Ship criteria were fixed before running.", "",
           "Process note: this check was run twice. The first run exposed a bug in the scoring code (alternative key phrases written "
           "`a || b` kept the spaces around each part, so an alternative next to punctuation could never match). The bug was fixed and the "
           "check re-run; every number was identical, because the affected alternatives were matched by their other form. No system, alias "
           "or threshold was changed between the runs.", "",
           "| criterion | result | verdict |", "|---|---|---|"]
    out += [f"| {n} | {r} | {'pass' if ok else '**FAIL**'} |" for n, r, ok in criteria]
    out += ["", f"**Verdict: {'PASS' if all(ok for *_, ok in criteria) else 'FAIL'}**", "", *HEADER]
    for k in ("A", chosen):
        out.append(row(NAMES[k], res[k], hold, systems[k], chunks))
    out += ["", "## Questions the chosen system still misses at top 3", "", "| question | language | key phrase | first relevant rank |", "|---|---|---|---|"]
    for g, rank in zip(s["questions"], s["ranks"]):
        if rank is None or rank > 3:
            out.append(f"| {g.question} | {g.language} | {g.phrase} | {rank or '>5'} |")
    REPORT_FINAL.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
