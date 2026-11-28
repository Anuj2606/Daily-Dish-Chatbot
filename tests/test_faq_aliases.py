"""Alias (multi-text) retrieval: unit tests with a fake encoder + data checks."""

import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from faq_loader import load_faq_pairs  # noqa: E402
from faq_retrieval import (  # noqa: E402
    DenseRetriever,
    FaissRetriever,
    MaxPoolRetriever,
    TfidfRetriever,
    faq_documents,
    load_aliases,
    texts_with_aliases,
)

ALIASES_CSV = ROOT / "data" / "faq_aliases.csv"


class FakeEncoder:
    def encode(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(256)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
            out.append(vec)
        return np.array(out)


DOCS = ["do you have parking valet is free", "do you accept upi and cards", "is there wifi for guests"]
ALIASES = {0: ["gaadi lagane ki jagah"], 1: ["payment kaise kar sakte hai", "gpay chalega kya"]}


def test_texts_with_aliases_builds_owner_map():
    texts, owner = texts_with_aliases(DOCS, ALIASES)
    assert owner == [0, 0, 1, 1, 1, 2]
    assert texts[1] == "gaadi lagane ki jagah" and len(texts) == 6
    texts2, owner2 = texts_with_aliases(DOCS, ALIASES, include_base=False)
    assert owner2 == [0, 1, 1] and texts2[0] == "gaadi lagane ki jagah"


def test_maxpool_scores_one_value_per_faq_and_alias_can_win():
    texts, owner = texts_with_aliases(DOCS, ALIASES)
    pooled = MaxPoolRetriever(DenseRetriever(FakeEncoder(), texts), owner, len(DOCS))
    plain = DenseRetriever(FakeEncoder(), DOCS)

    s = pooled.scores("gaadi lagane ki jagah")
    assert s.shape == (3,) and s.argmax() == 0
    assert s[0] > plain.scores("gaadi lagane ki jagah")[0]   # the alias helped
    assert pooled.search("gpay chalega kya", 1)[0].index == 1
    # a query matching no alias still reaches the original text
    assert pooled.search("is there wifi for guests", 1)[0].index == 2


def test_maxpool_never_scores_below_the_plain_retriever():
    texts, owner = texts_with_aliases(DOCS, ALIASES)
    pooled = MaxPoolRetriever(DenseRetriever(FakeEncoder(), texts), owner, len(DOCS))
    plain = DenseRetriever(FakeEncoder(), DOCS)
    for q in ("parking", "upi cards", "wifi", "something unrelated"):
        assert (pooled.scores(q) >= plain.scores(q) - 1e-9).all()


def test_maxpool_search_through_faiss_matches_scores():
    texts, owner = texts_with_aliases(DOCS, ALIASES)
    pooled = MaxPoolRetriever(FaissRetriever(FakeEncoder(), texts), owner, len(DOCS))
    for q in ("gaadi lagane ki jagah", "payment kaise kar sakte hai", "wifi for guests"):
        by_search = pooled.search(q, 3)
        by_scores = pooled.scores(q)
        assert by_search[0].index == int(by_scores.argmax())
        assert by_search[0].score == pytest.approx(float(by_scores.max()), abs=1e-5)


def test_maxpool_works_with_lexical_retrievers_too():
    texts, owner = texts_with_aliases(DOCS, ALIASES)
    pooled = MaxPoolRetriever(TfidfRetriever(texts), owner, len(DOCS))
    assert pooled.search("gpay chalega", 1)[0].index == 1


# ---------- the real alias file ----------

def test_alias_file_covers_every_faq_evenly():
    pairs = load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))
    aliases = load_aliases(ALIASES_CSV)
    assert set(aliases) == set(range(len(pairs)))
    counts = Counter(len(v) for v in aliases.values())
    assert len(counts) == 1, f"uneven alias counts {counts}: more aliases = unfair advantage"
    flat = [a.lower() for v in aliases.values() for a in v]
    assert len(flat) == len(set(flat)) and all(len(a) > 8 for a in flat)


def test_aliases_do_not_echo_any_evaluation_query():
    """Same near-duplicate guard used when the aliases were written."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    from eval_harness import load_faq_eval

    aliases = [a for v in load_aliases(ALIASES_CSV).values() for a in v]
    queries = [q.query for name in ("eval_faq.csv", "holdout_faq.csv", "holdout2_faq.csv", "holdout3_faq.csv", "holdout4_faq.csv")
               if (ROOT / "data" / name).exists()
               for q in load_faq_eval(ROOT / "data" / name)]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(aliases + queries)
    sim = (vec.transform(aliases) @ vec.transform(queries).T).toarray()
    assert sim.max() < 0.60, f"alias too close to an eval query: {sim.max():.2f}"
    assert not {a.lower() for a in aliases} & {q.lower() for q in queries}
