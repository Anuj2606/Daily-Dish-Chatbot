"""
Intent classifier for the Daily Dish chatbot (supervised learning).

Goal: given a message, predict WHAT the user wants.

    faq          "do you accept upi?"
    menu         "recommend something spicy"
    booking      "table for 4 kal raat 8 baje"
    complaint    "the food was cold"
    smalltalk    "hi", "thanks", "who are you"
    out_of_scope "who won the cricket match?", "book a flight to delhi"

Model = TF-IDF features + Logistic Regression
---------------------------------------------
Intuition: turn each message into numbers, then learn which numbers
point to which intent.

  1. TF-IDF turns text into a long vector with one slot per word / character
     pattern. A slot is big if the pattern is frequent in THIS message but
     rare overall, so "table" or "refund" count more than "the" or "is".
  2. We use word n-grams (1-2 words: "book a", "table for") AND character
     n-grams (2-5 letters inside words). Character n-grams make the model
     robust to typos and to romanised Hindi ("karna", "chahiye", "baje")
     that no English vocabulary would contain.
  3. Logistic regression learns one weight per feature per class and turns
     the scores into probabilities with softmax:
         P(class k | x) = exp(w_k . x) / sum_j exp(w_j . x)
     The highest probability is the prediction and ALSO a confidence.

Confidence threshold
--------------------
If the best probability is below `threshold`, the caller should not act on
the guess and should ask the user to clarify. The threshold is chosen with a
cost model on cross-validated predictions, never on the test set.
"""

from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import normalize

LABELS = ["faq", "menu", "booking", "complaint", "smalltalk", "out_of_scope"]


# ============================================================
# DATA
# ============================================================

def load_dataset(path):
    """Read a CSV with columns text,label -> (list of texts, list of labels)."""
    df = pd.read_csv(path)
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {unknown}")
    return df["text"].astype(str).tolist(), df["label"].tolist()


# ============================================================
# MODELS
# ============================================================

def build_tfidf_pipeline(C=10.0):
    """Word + character TF-IDF -> logistic regression (self-contained, small)."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                 lowercase=True, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", features),
        # class_weight="balanced": rare classes are not drowned out by big ones
        ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
    ])


class EmbeddingFeaturizer(BaseEstimator, TransformerMixin):
    """
    Sentence-embedding features (e.g. SentenceTransformer all-MiniLM-L6-v2).

    `encoder` is any object with .encode(list_of_texts) -> 2D array.
    Embeddings capture MEANING, so "cheap" and "budget" land close together
    even if the word never appeared in training.
    """

    def __init__(self, encoder=None):
        self.encoder = encoder

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return normalize(np.asarray(self.encoder.encode(list(X)), dtype="float32"))


def build_embedding_pipeline(encoder, C=10.0):
    return Pipeline([
        ("features", EmbeddingFeaturizer(encoder)),
        ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
    ])


# ============================================================
# EVALUATION
# ============================================================

def evaluate(y_true, y_pred, labels=LABELS):
    """Accuracy, macro-F1 (every class counts equally) and per-class detail."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "report": classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
    }


def confusion_table(confusion, labels=LABELS):
    """Plain-text confusion matrix: rows = true intent, columns = predicted."""
    width = max(len(label) for label in labels) + 2
    header = " " * width + "".join(f"{label[:9]:>10}" for label in labels)
    lines = [header]
    for label, row in zip(labels, confusion):
        lines.append(f"{label:<{width}}" + "".join(f"{n:>10}" for n in row))
    return "\n".join(lines)


def choose_threshold(y_true, proba, classes, wrong_cost=1.0, clarify_cost=0.3):
    """
    Pick the confidence threshold below which the bot asks a clarifying
    question instead of acting on its best guess.

    Choose it with a simple cost model (the costs are assumptions you can change):
        answer correctly   -> +1
        answer wrongly     -> -wrong_cost       (user is annoyed, wrong flow starts)
        ask to clarify     -> -clarify_cost     (costs one extra message, but safe)
    Asking pays off when P(correct) < (1 - clarify_cost) / (1 + wrong_cost) = 0.35.
    We take the threshold that maximises average utility on CROSS-VALIDATED
    predictions (never on the test set).

    Returns (threshold, share_of_messages_answered, accuracy_when_answered,
             accuracy_if_it_had_answered_the_abstained_ones).
    """
    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    correct = pred == y_true

    best_t, best_utility = 0.0, -np.inf
    for t in np.round(np.arange(0.0, 0.96, 0.01), 2):
        answered = conf >= t
        utility = (
            np.where(correct[answered], 1.0, -wrong_cost).sum()
            - clarify_cost * (~answered).sum()
        ) / len(conf)
        if utility > best_utility + 1e-9:  # strict: ties keep the LOWER threshold
            best_t, best_utility = float(t), utility

    answered = conf >= best_t
    abstained_acc = float(correct[~answered].mean()) if (~answered).any() else float("nan")
    return best_t, float(answered.mean()), float(correct[answered].mean()), abstained_acc


# ============================================================
# DEPLOYABLE MODEL
# ============================================================

@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict
    accepted: bool  # confidence >= threshold


class IntentClassifier:
    """A trained pipeline + the confidence threshold + metadata."""

    def __init__(self, pipeline, threshold=0.5, meta=None):
        self.pipeline = pipeline
        self.threshold = threshold
        self.meta = meta or {}

    @property
    def classes(self):
        return list(self.pipeline.classes_)

    def predict(self, text):
        proba = self.pipeline.predict_proba([text])[0]
        best = int(proba.argmax())
        confidence = float(proba[best])
        return Prediction(
            label=self.classes[best],
            confidence=confidence,
            probabilities=dict(zip(self.classes, map(float, proba))),
            accepted=confidence >= self.threshold,
        )

    def save(self, path):
        meta = dict(self.meta)
        meta.setdefault("sklearn_version", sklearn.__version__)
        meta.setdefault("trained_at", datetime.now().isoformat(timespec="seconds"))
        joblib.dump(
            {"pipeline": self.pipeline, "threshold": self.threshold, "meta": meta}, path
        )

    @classmethod
    def load(cls, path):
        blob = joblib.load(path)
        meta = blob.get("meta", {})
        model_version = meta.get("sklearn_version")
        if model_version and model_version != sklearn.__version__:
            raise ValueError(
                f"Intent model was trained with scikit-learn {model_version}, "
                f"but the current version is {sklearn.__version__}. "
                "Install the project's requirements or retrain the model."
            )
        return cls(blob["pipeline"], blob["threshold"], meta)


# ============================================================
# TRAINING RECIPE (shared by scripts/train_intent.py and the experiments)
# ============================================================

C_GRID = [1, 3, 10, 30, 100]


def fit_intent_model(X, y, seed=42, c_grid=C_GRID):
    """
    Pick C by 5-fold stratified cross-validation, choose the confidence
    threshold on out-of-fold probabilities, then fit on ALL the data.
    Returns (IntentClassifier, info dict).
    """
    from sklearn.model_selection import (
        GridSearchCV,
        StratifiedKFold,
        cross_val_predict,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(build_tfidf_pipeline(), {"clf__C": c_grid},
                          scoring="f1_macro", cv=cv, n_jobs=1).fit(X, y)
    best_c, cv_f1 = search.best_params_["clf__C"], search.best_score_
    proba = cross_val_predict(build_tfidf_pipeline(best_c), X, y, cv=cv, method="predict_proba")
    threshold, coverage, acc_answered, acc_abstained = choose_threshold(y, proba, sorted(set(y)))
    pipeline = build_tfidf_pipeline(best_c).fit(X, y)
    info = {"C": best_c, "cv_macro_f1": cv_f1, "threshold": threshold, "coverage": coverage,
            "accuracy_answered": acc_answered, "accuracy_abstained": acc_abstained, "n_train": len(X)}
    model = IntentClassifier(pipeline, threshold, meta={
        "model": "tfidf+logreg", "C": best_c, "cv_macro_f1": round(float(cv_f1), 4), "n_train": len(X)})
    return model, info


def load_datasets(*paths):
    """Concatenate several text,label CSVs (e.g. the base set plus an extra set)."""
    texts, labels = [], []
    for path in paths:
        t, l = load_dataset(path)
        texts += t
        labels += l
    return texts, labels


# ============================================================
# BASELINE: the old keyword router, expressed as a classifier
# ============================================================

def rule_based_intent(text):
    """
    What the app did before: regex rules. It can only say booking/menu/faq.
    Kept as the baseline to beat, and as a degraded mode if the model file
    cannot be loaded.
    """
    from menu_search import is_menu_query
    from reservation import is_reservation_query

    if is_reservation_query(text):
        return "booking"
    if is_menu_query(text):
        return "menu"
    return "faq"
