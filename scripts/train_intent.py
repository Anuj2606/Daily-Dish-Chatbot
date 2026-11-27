"""
Train and evaluate the intent classifier.

    python scripts/train_intent.py                 # TF-IDF model, saves models/intent_clf.joblib
    python scripts/train_intent.py --embeddings    # also compare MiniLM sentence embeddings
                                                   # (downloads the model on first run)

Experiment design (the part that makes this "real" ML, not a demo)
------------------------------------------------------------------
  data/intents_train.csv + data/intents_train_extra.csv
                           used for training AND model selection (cross-validation)
  data/intents_test.csv    touched only at the very end; never used to tune anything

Steps
  1. Baselines: always-guess-majority, and the old regex router.
  2. Pick the regularisation strength C with 5-fold stratified cross-validation.
  3. Choose the confidence threshold ("too unsure, ask the user") from
     cross-validated predictions with a cost model.
  4. Fit on all training data, evaluate ONCE on the test set.
  5. Save the model and write reports/intent_report.md.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
)

from intent_classifier import (  # noqa: E402
    LABELS,
    IntentClassifier,
    build_embedding_pipeline,
    build_tfidf_pipeline,
    choose_threshold,
    confusion_table,
    evaluate,
    load_dataset,
    load_datasets,
    rule_based_intent,
)

TRAIN_CSV = ROOT / "data" / "intents_train.csv"
EXTRA_CSV = ROOT / "data" / "intents_train_extra.csv"   # more FAQ phrasings + hard negatives (see reports/routing_experiment.md)
TEST_CSV = ROOT / "data" / "intents_test.csv"
MODEL_PATH = ROOT / "models" / "intent_clf.joblib"
REPORT_PATH = ROOT / "reports" / "intent_report.md"
C_GRID = [1, 3, 10, 30, 100]
SEED = 42


def per_class_table(result):
    lines = ["| intent | precision | recall | f1 | n |", "|---|---|---|---|---|"]
    for label in LABELS:
        r = result["report"][label]
        lines.append(
            f"| {label} | {r['precision']:.2f} | {r['recall']:.2f} | "
            f"{r['f1-score']:.2f} | {int(r['support'])} |"
        )
    return "\n".join(lines)


def tune(pipeline_factory, X, y, cv):
    """Cross-validated search over C. Returns the best C and its CV macro-F1."""
    search = GridSearchCV(
        pipeline_factory(), {"clf__C": C_GRID}, scoring="f1_macro", cv=cv, n_jobs=1
    )
    search.fit(X, y)
    return search.best_params_["clf__C"], search.best_score_


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-extra", action="store_true",
                        help="train on intents_train.csv only (the original v1 data)")
    parser.add_argument("--embeddings", action="store_true",
                        help="also evaluate sentence-embedding features (needs the model download)")
    args = parser.parse_args()

    X_train, y_train = load_datasets(*([TRAIN_CSV] if args.no_extra else [TRAIN_CSV, EXTRA_CSV]))
    X_test, y_test = load_dataset(TEST_CSV)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print(f"train: {len(X_train)} {dict(Counter(y_train))}")
    print(f"test : {len(X_test)} {dict(Counter(y_test))}")

    # near-duplicate check: identical text in both files would inflate the score
    overlap = {t.lower() for t in X_train} & {t.lower() for t in X_test}
    assert not overlap, f"train/test leakage: {overlap}"

    results = {}

    # ---------- baselines ----------
    majority = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    results["majority class"] = evaluate(y_test, majority.predict(X_test))
    results["old regex router"] = evaluate(y_test, [rule_based_intent(t) for t in X_test])

    # ---------- TF-IDF + logistic regression ----------
    best_c, cv_f1 = tune(build_tfidf_pipeline, X_train, y_train, cv)
    print(f"TF-IDF: best C={best_c}, CV macro-F1={cv_f1:.3f}")

    # threshold from cross-validated (out-of-sample) probabilities
    cv_proba = cross_val_predict(
        build_tfidf_pipeline(best_c), X_train, y_train, cv=cv, method="predict_proba"
    )
    classes = sorted(set(y_train))
    threshold, coverage, accepted_acc, abstained_acc = choose_threshold(y_train, cv_proba, classes)
    print(f"threshold={threshold:.2f} -> acts on {coverage:.0%} of messages at "
          f"{accepted_acc:.0%} accuracy; asks to clarify on the rest "
          f"(where the model is right only {abstained_acc:.0%} of the time)")

    pipeline = build_tfidf_pipeline(best_c).fit(X_train, y_train)
    model = IntentClassifier(pipeline, threshold, meta={
        "model": "tfidf+logreg",
        "C": best_c,
        "cv_macro_f1": round(cv_f1, 4),
        "n_train": len(X_train),
    })
    test_pred = pipeline.predict(X_test)
    results["TF-IDF + logistic regression"] = evaluate(y_test, test_pred)
    model.meta["test_macro_f1"] = round(results["TF-IDF + logistic regression"]["macro_f1"], 4)

    # ---------- optional: sentence embeddings ----------
    if args.embeddings:
        try:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer("all-MiniLM-L6-v2")
            emb_c, emb_cv = tune(lambda: build_embedding_pipeline(encoder), X_train, y_train, cv)
            emb = build_embedding_pipeline(encoder, emb_c).fit(X_train, y_train)
            results[f"MiniLM embeddings + logistic regression (C={emb_c}, CV {emb_cv:.3f})"] = \
                evaluate(y_test, emb.predict(X_test))
        except Exception as error:  # no internet / model not available
            print(f"[skipped embeddings] {type(error).__name__}: {error}")

    # ---------- test-set errors (for error analysis) ----------
    errors = [
        (text, true, pred, pipeline.predict_proba([text]).max())
        for text, true, pred in zip(X_test, y_test, test_pred)
        if true != pred
    ]

    # ---------- save + report ----------
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    REPORT_PATH.parent.mkdir(exist_ok=True)

    tfidf = results["TF-IDF + logistic regression"]
    lines = [
        "# Intent classifier report",
        "",
        f"Train: {len(X_train)} messages. Test: {len(X_test)} messages "
        "(separate file, used once, not for tuning).",
        "",
        "## Model comparison (test set)",
        "",
        "| model | accuracy | macro-F1 |",
        "|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    lines += [
        "",
        f"Chosen: TF-IDF + logistic regression, C={best_c} "
        f"(5-fold CV macro-F1 on train = {cv_f1:.3f}).",
        "",
        "## Per-intent results (chosen model, test set)",
        "",
        per_class_table(tfidf),
        "",
        "## Confusion matrix (rows = true intent, columns = predicted)",
        "",
        "```",
        confusion_table(tfidf["confusion"]),
        "```",
        "",
        "## Confidence threshold",
        "",
        f"threshold = {threshold:.2f}, chosen on cross-validated predictions with a cost model "
        "(wrong action = -1, clarifying question = -0.3, correct = +1). "
        f"The model acts on {coverage:.0%} of messages at {accepted_acc:.0%} accuracy; below the "
        f"threshold the bot asks the user to clarify (there the model is right only "
        f"{abstained_acc:.0%} of the time, so guessing would be worse).",
        "",
        f"## Test-set mistakes ({len(errors)})",
        "",
        "| message | true | predicted | confidence |",
        "|---|---|---|---|",
    ]
    for text, true, pred, conf in errors:
        lines.append(f"| {text} | {true} | {pred} | {conf:.2f} |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== test results ===")
    for name, r in results.items():
        print(f"{name:<70} acc={r['accuracy']:.3f}  macro-F1={r['macro_f1']:.3f}")
    print("\n" + per_class_table(tfidf))
    print("\n" + confusion_table(tfidf["confusion"]))
    print(f"\n{len(errors)} test mistakes:")
    for text, true, pred, conf in errors:
        print(f"  {text!r}: true={true} pred={pred} ({conf:.2f})")
    print(f"\nsaved {MODEL_PATH} and {REPORT_PATH}")
    np.set_printoptions()


if __name__ == "__main__":
    main()
