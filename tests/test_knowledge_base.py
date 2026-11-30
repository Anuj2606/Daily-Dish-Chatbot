"""Knowledge base: parsing, chunking, consistency with the booking rules, the gold set, and retrieval quality."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import knowledge_base as kb  # noqa: E402
from canned_replies import RESTAURANT_PHONE  # noqa: E402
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
    assert RESTAURANT_PHONE in corpus_text
    assert "123 Culinary Avenue" in corpus_text
    assert {500} == numbers_near(corpus_text, r"Rs\. (\d+)")           # the one cake-cutting fee, everywhere


def test_no_document_contradicts_the_alcohol_or_gst_policy(corpus_text):
    low = corpus_text.lower()
    assert "do not serve alcohol" in low and "5 percent" in low
    assert "serves alcohol" not in low and "happy hour" not in low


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
    top = kb.retrieve(retriever, chunks, "are pets allowed inside the restaurant", k=3)
    assert any(c.doc_id == "policies" and "Pets" in c.text for c, _ in top)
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
