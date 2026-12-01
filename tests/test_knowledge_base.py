"""Knowledge base: parsing, chunking, consistency with the booking rules, the gold set, and retrieval quality."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import knowledge_base as kb  # noqa: E402
from faq_loader import load_faq_pairs  # noqa: E402
from faq_retrieval import load_aliases  # noqa: E402
from kb_eval import contains, evaluate, load_gold, summarize  # noqa: E402
from reservation import CONFIG  # noqa: E402

DOC = """---
title: Sample
doc_id: sample
updated: 2026-01-01
---

# Sample

## First topic
One short sentence. Another short sentence.

## Second topic
Third sentence here.
"""


@pytest.fixture(scope="module")
def pairs():
    return load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf"))


@pytest.fixture(scope="module")
def chunks(pairs):
    return kb.build_chunks(faq_pairs=pairs)


@pytest.fixture(scope="module")
def corpus_text(chunks):
    return " ".join(c.text for c in chunks)


# ---------- parsing ----------

def test_parse_document():
    meta, sections = kb.parse_document(DOC)
    assert meta["doc_id"] == "sample" and meta["title"] == "Sample"
    assert [h for h, _ in sections] == ["First topic", "Second topic"]
    assert sections[0][1] == "One short sentence. Another short sentence."


@pytest.mark.parametrize("raw, message", [
    ("## no front matter\ntext", "front matter"),
    ("---\ntitle: X\n---\n## a\ntext", "missing"),
    ("---\ntitle: X\ndoc_id: x\nupdated: 1\n---\n# only a title\n", "no content"),
])
def test_malformed_documents_are_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        kb.parse_document(raw)


def test_duplicate_doc_ids_are_rejected(tmp_path):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(DOC, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        kb.load_documents(tmp_path)


def test_sentences_do_not_split_after_abbreviations():
    assert kb.split_sentences("A cake fee of Rs. 500 applies. Please call.") == ["A cake fee of Rs. 500 applies.", "Please call."]


# ---------- chunking ----------

def long_text(n=30):
    return " ".join(f"Sentence number {i} is here with some words." for i in range(n))


def test_long_sections_split_within_the_limit_and_lose_nothing():
    pieces = kb._split_long(long_text(), 40, 12)
    assert len(pieces) > 1 and all(kb.count_words(p) <= 40 for p in pieces)
    joined = " ".join(pieces)
    for i in range(30):
        assert f"Sentence number {i} is" in joined


def test_split_windows_overlap():
    pieces = kb._split_long(long_text(), 40, 12)
    for a, b in zip(pieces, pieces[1:]):
        last_sentence_of_a = kb.split_sentences(a)[-1]
        assert last_sentence_of_a in b                     # a fact on the boundary appears whole in the next chunk


def test_chunk_ids_are_unique_and_stable():
    meta, sections = kb.parse_document(DOC)
    a = kb.chunk_document(meta, sections)
    b = kb.chunk_document(meta, sections)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b] == ["sample#first-topic#0", "sample#second-topic#0"]
    split = kb.chunk_document(meta, [("Long", long_text())], max_words=40, overlap_words=10)
    assert len({c.chunk_id for c in split}) == len(split) > 1


def test_packing_merges_small_sections_only_up_to_the_limit():
    meta, sections = kb.parse_document(DOC)
    assert len(kb.chunk_document(meta, sections, max_words=200, pack=False)) == 2
    packed = kb.chunk_document(meta, sections, max_words=200, pack=True)
    assert len(packed) == 1 and "First topic" in packed[0].section
    assert len(kb.chunk_document(meta, sections, max_words=6, pack=True)) == 2


def test_header_is_optional_in_the_embedding():
    c = kb.Chunk("d#s#0", "d", "Policies", "Cake", "A fee applies.", "doc", 3)
    assert c.embed(header=True) == "Policies > Cake\nA fee applies." and c.embed(header=False) == "A fee applies."
    assert c.label == "Policies › Cake"


def test_chunks_roundtrip_through_disk(chunks, tmp_path):
    kb.save_chunks(chunks, tmp_path / "c.jsonl")
    assert kb.load_chunks(tmp_path / "c.jsonl") == chunks


# ---------- the real corpus ----------

def test_corpus_is_well_formed(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.text.strip() and c.section for c in chunks)
    assert all(c.n_words <= kb.DEFAULT_MAX_WORDS for c in chunks if c.kind == "doc")
    assert {c.doc_id for c in chunks} >= {"faq", "policies", "allergens_and_diets", "events_and_catering"}
    assert sum(c.kind == "faq" for c in chunks) == 31


def test_build_is_deterministic(pairs):
    assert kb.build_chunks(faq_pairs=pairs) == kb.build_chunks(faq_pairs=pairs)


def test_documents_are_marked_as_sample_data():
    for meta, _ in kb.load_documents():
        assert meta.get("sample") == "true", f"{meta['doc_id']}: remove sample: true only after replacing it with real facts"


def test_ingested_file_is_up_to_date(chunks):
    """data/kb_chunks.jsonl is committed so people can read it; fail if it is stale (run scripts/ingest.py)."""
    assert kb.load_chunks(ROOT / "data" / "kb_chunks.jsonl") == chunks


# ---------- consistency with the booking rules (one source of truth per fact) ----------

def clock(t):
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def test_opening_hours_match_the_booking_rules(corpus_text):
    (_, lunch_open, lunch_close), (_, dinner_open, dinner_close) = CONFIG["windows"]
    assert f"lunch from {clock(lunch_open)} to {clock(lunch_close)}" in corpus_text.lower().replace("lunch", "lunch") or \
        f"{clock(lunch_open)} to {clock(lunch_close)}" in corpus_text
    assert f"{clock(dinner_open)} to {clock(dinner_close)}" in corpus_text


def numbers_near(text, pattern):
    return {int(m) for m in re.findall(pattern, text)}


def test_rules_quoted_in_the_documents_match_the_booking_config(corpus_text):
    assert numbers_near(corpus_text, r"up to (\d+) guests") >= {CONFIG["max_party"]}
    assert numbers_near(corpus_text, r"up to (\d+) days in advance") == {CONFIG["max_days_ahead"]}
    assert numbers_near(corpus_text, r"(\d+) hours before the booking time") == {CONFIG["change_cutoff_min"] // 60}
    # the retired placeholder contact details and the invented fee are gone from every document
    assert "1234 5678" not in corpus_text and "Culinary Avenue" not in corpus_text and "Foodie Nagar" not in corpus_text
    assert not numbers_near(corpus_text, r"Rs\. (\d+)")


def test_no_document_contradicts_the_alcohol_or_gst_policy(corpus_text):
    low = corpus_text.lower()
    # No document may assert an alcohol policy or a tax rate: the sample records state neither.
    assert "do not state a policy on alcohol" in low and "5 percent" not in low
    assert "do not serve alcohol" not in low and "serves alcohol" not in low and "happy hour" not in low


# ---------- the gold set ----------

@pytest.fixture(scope="module")
def gold():
    return load_gold(ROOT / "data" / "kb_gold.csv")


def test_gold_set_is_sound(gold, corpus_text):
    assert len({g.id for g in gold}) == len(gold)
    for split in ("dev", "test"):
        part = [g for g in gold if g.split == split]
        assert sum(g.answerable for g in part) >= 25 and sum(not g.answerable for g in part) >= 5
    for g in gold:
        if g.answerable:
            assert contains(corpus_text, g.phrase), f"{g.id}: phrase not in the corpus: {g.phrase!r}"
        assert g.question.lower() not in corpus_text.lower()           # questions are not copied from the documents


# ---------- retrieval (fake encoder: always runs; real model: quality floor) ----------

class FakeEncoder:
    """Word-hashing bag-of-words embedder: same API as SentenceTransformer, no download."""

    def __init__(self, dim=512):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9']+", text.lower()):
                out[i, hash(word) % self.dim] += 1.0
        return out


def test_retrieval_with_fake_encoder_finds_the_right_chunk(chunks):
    retriever = kb.build_kb_retriever(FakeEncoder(), chunks, use_faiss=False)
    top = kb.retrieve(retriever, chunks, "how many days in advance can I book a table", k=3)
    assert any(c.doc_id == "policies" and "60 days in advance" in c.text for c, _ in top)
    assert all(isinstance(score, float) for _, score in top)


def test_faq_aliases_are_attached_to_their_faq_chunk(chunks):
    retriever = kb.build_kb_retriever(FakeEncoder(), chunks, {0: ["xyzzy plugh"]}, use_faiss=False)
    hit = retriever.search("xyzzy plugh", 1)[0]
    assert chunks[hit.index].chunk_id == "faq#1"


@pytest.fixture(scope="module")
def encoder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as error:   # noqa: BLE001
        pytest.skip(f"embedding model not available: {type(error).__name__}")


def test_real_model_retrieval_quality_floor(encoder, chunks, gold):
    """Floors with headroom (measured: dev 0.93, test 0.78 Recall@3): a chunking or index change that breaks retrieval fails here."""
    retriever = kb.build_kb_retriever(encoder, chunks, load_aliases(ROOT / "data" / "faq_aliases.csv"))
    pooled = summarize(evaluate(retriever, chunks, gold))
    assert pooled["recall@3"] >= 0.70 and pooled["recall@5"] >= 0.78 and pooled["mrr"] >= 0.55


# ============================================================
# Phase 2: aliases, reranking, the fresh holdout
# ============================================================

def test_every_document_chunk_has_aliases_and_no_alias_points_nowhere(chunks):
    aliases = kb.load_chunk_aliases(ROOT / "data" / "kb_aliases.csv")
    doc_ids = {c.chunk_id for c in chunks if c.kind == "doc"}
    assert set(aliases) == doc_ids                                   # none missing, none for a chunk that no longer exists
    assert all(len(v) >= 3 for v in aliases.values())


def test_aliases_do_not_echo_evaluation_questions():
    """An alias that is a near-copy of a gold/holdout question would make the measured recall meaningless."""
    import csv
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    aliases = [a for v in kb.load_chunk_aliases(ROOT / "data" / "kb_aliases.csv").values() for a in v]
    queries = [g.question for f in ("kb_gold.csv", "kb_holdout.csv") for g in load_gold(ROOT / "data" / f)]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(aliases + queries)
    sim = cosine_similarity(vec.transform(aliases), vec.transform(queries))
    assert sim.max() < 0.60, f"alias too close to an evaluation question: {sim.max():.2f}"


def test_holdout_is_sound_and_separate_from_the_dev_gold(corpus_text):
    holdout = load_gold(ROOT / "data" / "kb_holdout.csv")
    dev = load_gold(ROOT / "data" / "kb_gold.csv")
    assert {g.split for g in holdout} == {"holdout"}
    assert len({g.id for g in holdout}) == len(holdout) and not {g.id for g in holdout} & {g.id for g in dev}
    assert not {g.question.lower() for g in holdout} & {g.question.lower() for g in dev}      # no question reused
    assert sum(g.language == "hinglish" for g in holdout) >= 20
    for g in holdout:
        assert (not g.answerable) or contains(corpus_text, g.phrase), f"{g.id}: {g.phrase!r} not in the corpus"


def test_alternative_phrases():
    assert contains("Just type book a table in this chat.", "Bookings can be made in this chat || Just type book a table")
    assert not contains("nothing here", "a || b")


def test_reranker_reorders_candidates_and_keeps_the_first_stage_score(chunks):
    first = kb.build_kb_retriever(FakeEncoder(), chunks, use_faiss=False)
    seen = {}

    def scorer(pairs):                       # prefers chunks that mention "valet"
        seen["n"] = len(pairs)
        return [10.0 if "valet" in text.lower() else 0.0 for _, text in pairs]

    reranked = kb.RerankedRetriever(first, scorer, chunks, candidates=8)
    plain = first.search("where do I leave my vehicle", 8)
    hits = reranked.search("where do I leave my vehicle", 3)
    assert seen["n"] == 8 and len(hits) == 3
    assert all(isinstance(h.first_stage_score, float) for h in hits)
    assert hits[0].score >= hits[1].score >= hits[2].score
    if any("valet" in chunks[h.index].text.lower() for h in plain):
        assert "valet" in chunks[hits[0].index].text.lower()


def test_reranker_handles_k_larger_than_candidates_and_empty_input(chunks):
    first = kb.build_kb_retriever(FakeEncoder(), chunks, use_faiss=False)
    reranked = kb.RerankedRetriever(first, lambda pairs: [0.0] * len(pairs), chunks, candidates=4)
    assert len(reranked.search("parking", 10)) == 4

    class Empty:
        def search(self, q, k):
            return []

    assert kb.RerankedRetriever(Empty(), lambda p: [], chunks).search("x", 3) == []


def test_production_builder_without_reranker_is_the_first_stage(chunks):
    r = kb.build_production_retriever(FakeEncoder(), chunks, {}, kb.load_chunk_aliases(ROOT / "data" / "kb_aliases.csv"),
                                      scorer=False, use_faiss=False)
    assert not isinstance(r, kb.RerankedRetriever)
    r2 = kb.build_production_retriever(FakeEncoder(), chunks, {}, {}, scorer=lambda pairs: [0.0] * len(pairs), use_faiss=False)
    assert isinstance(r2, kb.RerankedRetriever) and r2.candidates == kb.RERANK_CANDIDATES


def test_lexical_options(chunks):
    for option in ("tfidf", "bm25"):
        r = kb.build_kb_retriever(FakeEncoder(), chunks, use_faiss=False, lexical=option)
        assert kb.retrieve(r, chunks, "are pets allowed", 3)
    with pytest.raises(ValueError):
        kb.build_kb_retriever(FakeEncoder(), chunks, use_faiss=False, lexical="nope")


@pytest.fixture(scope="module")
def production(encoder, chunks):
    try:
        return kb.build_production_retriever(encoder, chunks, load_aliases(ROOT / "data" / "faq_aliases.csv"),
                                             kb.load_chunk_aliases(ROOT / "data" / "kb_aliases.csv"))
    except Exception as error:   # noqa: BLE001
        pytest.skip(f"cross-encoder not available: {type(error).__name__}")


def test_production_retrieval_floor_on_the_holdout(production, chunks):
    """
    Regression floor, NOT a tuning target: measured on the fresh holdout Recall@3 0.85, Hinglish 0.76 (reports/kb_retrieval_final.md).
    Tuning anything against these questions would turn the holdout into development data.
    """
    holdout = load_gold(ROOT / "data" / "kb_holdout.csv")
    result = evaluate(production, chunks, holdout)
    hinglish = [v for g, v in zip(result["questions"], result["recall@3"]) if g.language == "hinglish"]
    assert np.mean(result["recall@3"]) >= 0.75 and np.mean(hinglish) >= 0.60
