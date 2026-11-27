"""
Retrievers: given a question, rank a list of documents (FAQ entries or dishes).

Several interchangeable retrievers so the evaluation harness can compare them
fairly. Pure Python / numpy / scikit-learn (no Streamlit); the embedding model
is injected, so tests can pass a fake one.

Every retriever has:
    scores(query) -> 1D numpy array, one score per document (higher = better)
    search(query, k) -> [Hit(index, score), ...] best first

Intuition for the three families
--------------------------------
  Lexical (TF-IDF, BM25): match WORDS. Fast, exact, great when the user reuses
      the document's vocabulary ("gst", "parking"), blind to synonyms
      ("bring a cake" vs "outside cake").
  Dense (embeddings): match MEANING. Handles paraphrase, but can confuse
      related-yet-different questions and has no idea about rare keywords.
  Hybrid: combine both, hoping to get the strengths of each.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from faq_loader import split_question_answer


# Minimum cosine similarity for the app to answer from the FAQ; below it the
# bot says "I couldn't find that". Chosen on the DEV split of data/eval_faq.csv
# (0.429, rounded) with `python scripts/run_eval.py`; on the TEST split this
# raised utility per query from 0.05 (the old L2<=0.9 rule, i.e. cosine 0.595)
# to 0.31. tests/test_faq_retrieval.py checks it still matches the harness.
FAQ_MIN_COSINE = 0.43


@dataclass
class Hit:
    index: int
    score: float


class Retriever:
    name = "retriever"

    def scores(self, query):
        raise NotImplementedError

    def search(self, query, k=3):
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(int(i), float(s[i])) for i in order]


# ------------------------------------------------------------
# Dense (sentence embeddings)
# ------------------------------------------------------------

class DenseRetriever(Retriever):
    """
    Embed documents once; score = cosine similarity with the query embedding.

    `encoder` is any object with .encode(list_of_str) -> 2D array.
    Some models want a prefix on queries (e.g. BGE); pass `query_prefix`.

    Note: all-MiniLM-L6-v2 already outputs unit-length vectors, so L2 distance
    and cosine give the SAME ranking (d^2 = 2 - 2*cos). We normalise anyway so
    this holds for any model.
    """

    def __init__(self, encoder, texts, query_prefix="", name="dense"):
        self.encoder = encoder
        self.query_prefix = query_prefix
        self.name = name
        self.doc_vectors = normalize(np.asarray(encoder.encode(list(texts)), dtype="float32"))

    def scores(self, query):
        q = np.asarray(self.encoder.encode([self.query_prefix + query]), dtype="float32")
        return (self.doc_vectors @ normalize(q)[0]).astype(float)


class FaissRetriever(DenseRetriever):
    """
    Same scores as DenseRetriever, but .search() runs through a FAISS index
    (inner product on unit vectors == cosine). With only ~30 documents FAISS
    is not needed for speed; it is kept because it is what you would scale
    up with, and a test proves it ranks identically to the plain version.
    """

    def __init__(self, encoder, texts, query_prefix="", name="dense+faiss"):
        super().__init__(encoder, texts, query_prefix, name)
        import faiss

        self.index = faiss.IndexFlatIP(self.doc_vectors.shape[1])
        self.index.add(self.doc_vectors)

    def search(self, query, k=3):
        q = normalize(np.asarray(self.encoder.encode([self.query_prefix + query]), dtype="float32"))
        scores, ids = self.index.search(q, min(k, len(self.doc_vectors)))
        return [Hit(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


# ------------------------------------------------------------
# Lexical
# ------------------------------------------------------------

class TfidfRetriever(Retriever):
    """Word + character n-gram TF-IDF, cosine similarity."""

    def __init__(self, texts, name="tfidf"):
        self.name = name
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        self.doc_matrix = normalize(self.vectorizer.fit_transform(list(texts)))

    def scores(self, query):
        q = normalize(self.vectorizer.transform([query]))
        return (self.doc_matrix @ q.T).toarray().ravel()


_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


class Bm25Retriever(Retriever):
    """
    Okapi BM25: TF-IDF's smarter cousin.

        score(q, d) = sum over query words w of
            idf(w) * f(w,d) * (k1 + 1) / (f(w,d) + k1 * (1 - b + b * |d| / avg_len))

    f(w,d) is the word count in the doc; the denominator makes repeated words
    saturate (k1) and normalises for document length (b).
    """

    def __init__(self, texts, k1=1.5, b=0.75, name="bm25"):
        self.name = name
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(c.values()) for c in self.docs], dtype=float)
        self.avg_len = self.lengths.mean() if len(self.docs) else 0.0
        n = len(self.docs)
        df = Counter(w for doc in self.docs for w in doc)
        self.idf = {w: math.log((n - d + 0.5) / (d + 0.5) + 1.0) for w, d in df.items()}

    def scores(self, query):
        out = np.zeros(len(self.docs))
        for w in set(tokenize(query)):
            if w not in self.idf:
                continue
            for i, doc in enumerate(self.docs):
                f = doc.get(w, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    out[i] += self.idf[w] * f * (self.k1 + 1) / norm
        return out


# ------------------------------------------------------------
# Hybrid
# ------------------------------------------------------------

class LinearHybridRetriever(Retriever):
    """score = alpha * dense_cosine + (1 - alpha) * tfidf_cosine  (both are cosines)."""

    def __init__(self, dense, lexical, alpha=0.7, name="hybrid"):
        self.dense, self.lexical, self.alpha, self.name = dense, lexical, alpha, name

    def scores(self, query):
        return self.alpha * self.dense.scores(query) + (1 - self.alpha) * self.lexical.scores(query)


class RrfHybridRetriever(Retriever):
    """
    Reciprocal Rank Fusion: score = sum over retrievers of 1 / (k + rank).
    Uses only RANKS, so it needs no score calibration. The fused score is not
    a probability, so it is a poor basis for an "I don't know" threshold.
    """

    def __init__(self, retrievers, k=60, name="rrf"):
        self.retrievers, self.k, self.name = retrievers, k, name

    def scores(self, query):
        total = None
        for r in self.retrievers:
            s = r.scores(query)
            ranks = np.empty(len(s), dtype=int)
            ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
            part = 1.0 / (self.k + ranks)
            total = part if total is None else total + part
        return total


# ------------------------------------------------------------
# What text do we index for each FAQ?
# ------------------------------------------------------------

def faq_documents(faq_pairs, mode="qa"):
    """
    mode "qa": question + answer (what the app indexed originally)
    mode "q" : question only. User questions resemble FAQ QUESTIONS, so
               matching question-to-question is often cleaner than
               matching a question against a long answer.
    """
    docs = []
    for chunk in faq_pairs:
        question, answer = split_question_answer(chunk)
        docs.append(f"{question} {answer}" if mode == "qa" else question)
    return docs
