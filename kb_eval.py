"""
Evaluating retrieval over chunks, independent of how the text was chunked.

Each gold question has a short ANSWER PHRASE (a few words that must be read to answer it). A retrieved chunk is
"relevant" if it contains that phrase. Because relevance is defined by text, not by chunk id, the same gold set can
compare different chunk sizes fairly (chunk ids change with the chunking; the phrase does not).

Caveat: a phrase cut in half by a chunk boundary is found in no chunk, which is exactly the failure that overlap
is meant to prevent, so it correctly counts against a chunking.
"""

import csv
import re
from dataclasses import dataclass

import numpy as np


@dataclass
class GoldQuestion:
    id: str
    split: str
    language: str
    question: str
    phrase: str

    @property
    def answerable(self):
        return bool(self.phrase)


def normalize(text):
    return re.sub(r"\s+", " ", text).lower()


def load_gold(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [GoldQuestion(r["id"], r["split"], r["language"], r["question"], r["answer_phrase"].strip())
                for r in csv.DictReader(f)]


def contains(chunk_text, phrase):
    """True if the chunk contains the phrase, or ANY of several alternatives written as "a || b" (two chunks can both answer)."""
    text = normalize(chunk_text)
    return any(normalize(p).strip() in text for p in phrase.split("||") if p.strip())


def first_relevant_rank(ranked_chunks, phrase):
    """1-based rank of the first chunk containing `phrase`, or None."""
    for rank, chunk in enumerate(ranked_chunks, start=1):
        if contains(chunk.text, phrase):
            return rank
    return None


def evaluate(retriever, chunks, gold, split=None, ks=(1, 3, 5), k_words=3):
    """
    Per-question results for the answerable questions of `split`:
        ranks[i]        first relevant rank (None if not in the top max(ks))
        words_top[i]    words in the top `k_words` chunks (what an LLM would have to read)
    and the aggregate: recall@k, MRR.
    """
    rows = [g for g in gold if g.answerable and (split is None or g.split == split)]
    kmax = max(ks)
    ranks, words = [], []
    for g in rows:
        hits = retriever.search(g.question, kmax)
        ranked = [chunks[h.index] for h in hits]
        ranks.append(first_relevant_rank(ranked, g.phrase))
        words.append(sum(c.n_words for c in ranked[:k_words]))
    out = {f"recall@{k}": [1.0 if r is not None and r <= k else 0.0 for r in ranks] for k in ks}
    out["rr"] = [1.0 / r if r else 0.0 for r in ranks]
    out["words_top"] = [float(w) for w in words]
    out["questions"] = rows
    out["ranks"] = ranks
    return out


def summarize(result):
    return {
        "n": len(result["questions"]),
        **{k: float(np.mean(v)) for k, v in result.items() if k.startswith("recall@")},
        "mrr": float(np.mean(result["rr"])),
        "words_top3": float(np.mean(result["words_top"])),
    }
