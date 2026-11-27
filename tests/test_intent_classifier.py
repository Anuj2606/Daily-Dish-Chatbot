"""Tests for the intent classifier: data quality, model quality gate, plumbing."""

import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intent_classifier import (  # noqa: E402
    LABELS,
    IntentClassifier,
    build_embedding_pipeline,
    build_tfidf_pipeline,
    choose_threshold,
    evaluate,
    load_dataset,
    rule_based_intent,
)

TRAIN_CSV = ROOT / "data" / "intents_train.csv"
TEST_CSV = ROOT / "data" / "intents_test.csv"
MODEL_PATH = ROOT / "models" / "intent_clf.joblib"


@pytest.fixture(scope="module")
def data():
    X_train, y_train = load_dataset(TRAIN_CSV)
    X_test, y_test = load_dataset(TEST_CSV)
    return X_train, y_train, X_test, y_test


@pytest.fixture(scope="module")
def trained(data):
    X_train, y_train, _, _ = data
    return build_tfidf_pipeline(C=100).fit(X_train, y_train)


# ---------- data quality ----------

def test_every_label_has_enough_examples(data):
    X_train, y_train, X_test, y_test = data
    for label in LABELS:
        assert Counter(y_train)[label] >= 40, label
        assert Counter(y_test)[label] >= 20, label


def test_no_leakage_between_train_and_test(data):
    X_train, _, X_test, _ = data
    assert not {t.lower() for t in X_train} & {t.lower() for t in X_test}


def test_no_duplicates_or_empty_rows(data):
    X_train, _, X_test, _ = data
    for texts in (X_train, X_test):
        lowered = [t.lower().strip() for t in texts]
        assert all(lowered)
        assert len(lowered) == len(set(lowered))


# ---------- quality gate ----------

def test_model_beats_the_regex_router_by_a_wide_margin(data, trained):
    _, _, X_test, y_test = data
    model = evaluate(y_test, trained.predict(X_test))
    rules = evaluate(y_test, [rule_based_intent(t) for t in X_test])
    assert model["macro_f1"] >= 0.80          # observed 0.878 when written
    assert model["macro_f1"] > rules["macro_f1"] + 0.30


def test_no_intent_collapses(data, trained):
    _, _, X_test, y_test = data
    report = evaluate(y_test, trained.predict(X_test))["report"]
    for label in LABELS:
        assert report[label]["recall"] >= 0.6, label


@pytest.mark.parametrize(
    "text, expected",
    [
        ("table for 4 kal raat 8 baje", "booking"),
        ("the food was cold", "complaint"),
        ("hello", "smalltalk"),
        ("book a flight to delhi", "out_of_scope"),  # has "book", is not a table
        ("do you accept upi", "faq"),
    ],
)
def test_sanity_predictions(trained, text, expected):
    assert trained.predict([text])[0] == expected


# ---------- wrapper ----------

def test_intent_classifier_predict_and_threshold(trained):
    model = IntentClassifier(trained, threshold=0.5)
    p = model.predict("the food was cold")
    assert p.label == "complaint"
    assert 0 < p.confidence <= 1
    assert abs(sum(p.probabilities.values()) - 1) < 1e-6
    assert p.accepted == (p.confidence >= 0.5)
    assert not IntentClassifier(trained, threshold=1.01).predict("hello").accepted


def test_save_and_load_roundtrip(trained, tmp_path):
    path = tmp_path / "m.joblib"
    IntentClassifier(trained, 0.4, {"note": "x"}).save(path)
    loaded = IntentClassifier.load(path)
    assert loaded.threshold == 0.4
    assert loaded.meta["note"] == "x" and "sklearn_version" in loaded.meta
    assert loaded.predict("table for 2 tonight").label == "booking"


def test_committed_model_artifact_loads():
    try:
        model = IntentClassifier.load(MODEL_PATH)
    except Exception as error:  # e.g. different scikit-learn version
        pytest.skip(f"retrain the model (python scripts/train_intent.py): {error}")
    assert model.predict("table for 4 tomorrow").label == "booking"
    assert 0.2 < model.threshold < 0.9


# ---------- confidence threshold ----------

def test_choose_threshold_abstains_only_on_unreliable_predictions():
    classes = ["a", "b"]
    # 60 confident-and-right, 20 unsure-and-wrong-more-often-than-not
    proba = np.array([[0.95, 0.05]] * 60 + [[0.55, 0.45]] * 20)
    y = np.array(["a"] * 60 + ["b"] * 15 + ["a"] * 5)
    t, answered, acc_answered, acc_abstained = choose_threshold(y, proba, classes)
    assert 0.55 < t <= 0.95            # the unsure group is held back
    assert answered == pytest.approx(0.75)
    assert acc_answered == 1.0 and acc_abstained == pytest.approx(0.25)


def test_choose_threshold_answers_everything_when_model_is_reliable():
    proba = np.array([[0.9, 0.1]] * 30 + [[0.4, 0.6]] * 30)
    y = np.array(["a"] * 30 + ["b"] * 30)
    t, answered, acc_answered, _ = choose_threshold(y, proba, ["a", "b"])
    assert t == 0.0 and answered == 1.0 and acc_answered == 1.0


# ---------- embedding variant (plumbing, with a fake encoder) ----------

class FakeEncoder:
    def encode(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(256)
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
            out.append(vec)
        return np.array(out)


def test_embedding_pipeline_trains_and_predicts(data):
    X_train, y_train, X_test, y_test = data
    pipeline = build_embedding_pipeline(FakeEncoder(), C=30).fit(X_train, y_train)
    result = evaluate(y_test, pipeline.predict(X_test))
    assert result["macro_f1"] > 0.5  # far above the 0.17 chance level
