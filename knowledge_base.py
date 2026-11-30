"""
The knowledge base for retrieval-augmented answers: documents -> chunks -> a searchable index.

Pure Python (no Streamlit); the embedding model is injected, so tests can pass a fake one.

Why chunks, and why they need care
----------------------------------
A retriever returns pieces of text, and the LLM later reads ONLY those pieces. So the piece size is
a real design decision:

  * too big  -> one chunk mixes several topics; its embedding is a blurry average, search gets noisy,
                and the prompt fills up with irrelevant sentences;
  * too small -> a chunk like "It is not used during heavy rain." has lost its subject ("the
                courtyard"), so it can neither be found nor understood on its own.

What this module does about it
  1. Split by the document's own structure first (a "## heading" is a topic boundary).
  2. Only if a section is longer than `max_words`, split it at SENTENCE boundaries, with a small
     overlap so a fact on a boundary appears whole in at least one chunk.
  3. Optionally pack short consecutive sections together up to `max_words` (`pack=True`).
  4. Give every chunk a header ("Policies > Bringing a cake") that is added to the text that gets
     embedded, so a chunk never loses what it is about ("contextual chunk headers").
  5. Keep metadata (document, section, source label) so answers can cite where they came from.

Document format (knowledge/*.md): a front-matter block, then markdown.

    ---
    title: Policies
    doc_id: policies
    updated: 2026-11-01
    sample: true
    ---
    # Title            (ignored: the title comes from the front matter)
    ## Section heading
    Text...
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from faq_loader import split_question_answer
from faq_retrieval import (
    Bm25Retriever,
    DenseRetriever,
    FaissRetriever,
    Hit,
    LinearHybridRetriever,
    MaxPoolRetriever,
    Retriever,
    RrfHybridRetriever,
    TfidfRetriever,
    texts_with_aliases,
)

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"

# Defaults; scripts/experiment_chunking.py shows how they were chosen.
DEFAULT_MAX_WORDS = 200
DEFAULT_OVERLAP_WORDS = 30
DEFAULT_PACK = False
# Embed "Title > Section" together with the text? Chosen by the pre-registered rule in scripts/experiment_chunking.py
# (see reports/kb_chunking.md): no. The two are statistically indistinguishable on the gold set (test Recall@3 0.78 vs
# 0.78); packing sections into big chunks is what clearly hurts. Revisit with a larger gold set.
EMBED_HEADER = False

REQUIRED_FRONT_MATTER = ("title", "doc_id", "updated")


# ============================================================
# DATA
# ============================================================

@dataclass(frozen=True)
class Chunk:
    chunk_id: str        # stable and human-readable: "policies#bringing-a-cake#0"
    doc_id: str          # "policies", or "faq" for FAQ entries
    title: str           # document title
    section: str         # section heading ("Bringing a cake"), or "FAQ #12"
    text: str            # what the LLM will read
    kind: str            # "doc" | "faq"
    n_words: int

    @property
    def label(self):
        """Short source label for citations: 'Policies › Bringing a cake'."""
        return f"{self.title} › {self.section}" if self.kind == "doc" else self.section

    def embed(self, header=None):
        """The text that is embedded: the chunk, optionally with its header ("Title > Section") in front of it."""
        header = EMBED_HEADER if header is None else header
        return f"{self.title} > {self.section}\n{self.text}" if header and self.kind == "doc" else self.text


def count_words(text):
    return len(text.split())


# ============================================================
# PARSING
# ============================================================

def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def parse_document(raw, source_name="document"):
    """-> (meta dict, [(section_heading, text), ...]). Raises ValueError for a malformed document."""
    match = re.match(r"\s*---\s*\n(.*?)\n---\s*\n(.*)", raw, re.DOTALL)
    if not match:
        raise ValueError(f"{source_name}: missing front matter (--- ... ---)")
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    missing = [k for k in REQUIRED_FRONT_MATTER if not meta.get(k)]
    if missing:
        raise ValueError(f"{source_name}: front matter is missing {missing}")

    sections, heading, lines = [], None, []

    def flush():
        body = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if body:
            sections.append((heading or meta["title"], body))

    for line in match.group(2).splitlines():
        if line.startswith("## "):
            flush()
            heading, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue                      # the title comes from the front matter
        else:
            lines.append(line)
    flush()
    if not sections:
        raise ValueError(f"{source_name}: no content")
    return meta, sections


_ABBREVIATIONS = ("Rs.", "No.", "Dr.", "Mr.", "Mrs.", "St.")


def split_sentences(text):
    """Split at sentence ends, not after abbreviations such as 'Rs. 500'."""
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr + " ", abbr + "\x00")   # \x00 is not whitespace for the regex below
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)
    return [p.replace("\x00", " ").strip() for p in parts if p.strip()]


# ============================================================
# CHUNKING
# ============================================================

def _split_long(text, max_words, overlap_words):
    """Split one long section into windows of at most ~max_words, at sentence boundaries, with overlap."""
    sentences = split_sentences(text)
    windows, current = [], []
    for sentence in sentences:
        if current and count_words(" ".join(current + [sentence])) > max_words:
            windows.append(current)
            carry, size = [], 0                       # carry the last sentences (up to overlap_words) forward
            for prev in reversed(current):
                size += count_words(prev)
                if size > overlap_words:
                    break
                carry.insert(0, prev)
            current = carry
        current.append(sentence)
    if current:                                       # always holds at least one sentence not yet emitted
        windows.append(current)
    return [" ".join(w) for w in windows]


def chunk_document(meta, sections, max_words=DEFAULT_MAX_WORDS, overlap_words=DEFAULT_OVERLAP_WORDS, pack=DEFAULT_PACK):
    """Sections -> Chunks (see the module docstring for the rules)."""
    doc_id, title = meta["doc_id"], meta["title"]
    units = []                                        # (section heading, text)
    for heading, body in sections:
        if count_words(body) <= max_words:
            units.append((heading, body))
        else:
            units.extend((heading, piece) for piece in _split_long(body, max_words, overlap_words))

    if pack:                                          # merge consecutive small units up to max_words
        packed = []
        for heading, body in units:
            if packed and count_words(packed[-1][1] + " " + body) <= max_words:
                prev_heading, prev_body = packed[-1]
                label = prev_heading if heading == prev_heading or heading in prev_heading else f"{prev_heading}; {heading}"
                packed[-1] = (label, prev_body + " " + body)
            else:
                packed.append((heading, body))
        units = packed

    chunks, seen = [], {}
    for heading, body in units:
        base = f"{doc_id}#{slug(heading)}"
        n = seen.get(base, 0)
        seen[base] = n + 1
        chunks.append(Chunk(f"{base}#{n}", doc_id, title, heading, body, "doc", count_words(body)))
    return chunks


def load_documents(directory=KNOWLEDGE_DIR):
    """-> [(meta, sections)], one per *.md file, sorted by file name (so chunk order is deterministic)."""
    documents = []
    for path in sorted(Path(directory).glob("*.md")):
        documents.append(parse_document(path.read_text(encoding="utf-8"), path.name))
    if not documents:
        raise ValueError(f"no .md documents in {directory}")
    ids = [m["doc_id"] for m, _ in documents]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate doc_id among {ids}")
    return documents


def faq_chunks(faq_pairs):
    """Each FAQ entry is already one self-contained unit: keep it whole."""
    chunks = []
    for i, pair in enumerate(faq_pairs, start=1):
        question, answer = split_question_answer(pair)
        text = f"Q: {question} A: {answer}"
        chunks.append(Chunk(f"faq#{i}", "faq", "FAQ", f"FAQ #{i}: {question}", text, "faq", count_words(text)))
    return chunks


def build_chunks(directory=KNOWLEDGE_DIR, faq_pairs=None, max_words=DEFAULT_MAX_WORDS,
                 overlap_words=DEFAULT_OVERLAP_WORDS, pack=DEFAULT_PACK):
    chunks = []
    for meta, sections in load_documents(directory):
        chunks.extend(chunk_document(meta, sections, max_words, overlap_words, pack))
    if faq_pairs:
        chunks.extend(faq_chunks(faq_pairs))
    return chunks


# ============================================================
# STORING (an inspectable artifact: open the file and read what the model will see)
# ============================================================

def save_chunks(chunks, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


# ============================================================
# SEARCHING
# ============================================================

def load_chunk_aliases(path):
    """data/kb_aliases.csv (chunk_id, alias) -> {chunk_id: [alias, ...]}"""
    import csv

    aliases = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            aliases.setdefault(row["chunk_id"], []).append(row["alias"].strip())
    return aliases


def build_kb_retriever(encoder, chunks, faq_aliases=None, use_faiss=True, header=None, chunk_aliases=None,
                       lexical=None, alpha=0.7):
    """
    One index over every chunk. A chunk is indexed as its own text plus any alias phrasings, and scores as its
    best-matching text (exactly like the production FAQ retriever). Returns a retriever whose hit.index indexes `chunks`.

        faq_aliases    {0-based FAQ index: [alias, ...]}      (data/faq_aliases.csv)
        chunk_aliases  {chunk_id: [alias, ...]}               (data/kb_aliases.csv)
        lexical        None  -> dense only
                       "tfidf" -> alpha * dense + (1 - alpha) * tf-idf cosine
                       "bm25"  -> reciprocal-rank fusion of dense and BM25 (rank-based; scores are not cosines)
    """
    by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
    aliases = {}
    for faq_number, texts in (faq_aliases or {}).items():
        if f"faq#{faq_number + 1}" in by_id:
            aliases.setdefault(by_id[f"faq#{faq_number + 1}"], []).extend(texts)
    for chunk_id, texts in (chunk_aliases or {}).items():
        if chunk_id in by_id:
            aliases.setdefault(by_id[chunk_id], []).extend(texts)
    texts, owner = texts_with_aliases([c.embed(header) for c in chunks], aliases)
    dense = (FaissRetriever if use_faiss else DenseRetriever)(encoder, texts)
    if lexical == "tfidf":
        inner = LinearHybridRetriever(dense, TfidfRetriever(texts), alpha, name="dense+tfidf")
    elif lexical == "bm25":
        inner = RrfHybridRetriever([dense, Bm25Retriever(texts)], name="dense+bm25")
    elif lexical is None:
        inner = dense
    else:
        raise ValueError(f"unknown lexical option {lexical!r}")
    return MaxPoolRetriever(inner, owner, len(chunks), name="kb")


class RerankedRetriever(Retriever):
    """
    Two-stage retrieval: a fast first stage fetches `candidates` chunks, then a cross-encoder reads each
    (question, chunk) pair TOGETHER and re-orders them.

    Why: the first stage compares two separately computed vectors (fast, approximate). A cross-encoder sees both texts at once
    and can tell "Is the courtyard open when it rains?" from "The courtyard is the garden seating area", but it is far slower,
    so it only ever looks at a short candidate list.

    `scorer(list_of_(query, text)) -> list of floats` is injected (a CrossEncoder.predict in production, a fake in tests).
    Hits carry the cross-encoder score; `first_stage_score` keeps the original cosine, which is the value to use for an
    "I don't know" threshold (cross-encoder scores are not cosines).
    """

    def __init__(self, first_stage, scorer, chunks, candidates=10, name="reranked"):
        self.first, self.scorer, self.chunks, self.candidates, self.name = first_stage, scorer, chunks, candidates, name

    def search(self, query, k=3):
        return self.search_detailed(query, k)[0]

    def search_detailed(self, query, k=3):
        """-> (hits, best_first_stage): the re-ordered top k, and the best FIRST-STAGE cosine among ALL candidates
        (the value to gate on: the reranker may put a lower-cosine chunk first, but "is anything close at all?" is a
        question about the first stage)."""
        found = self.first.search(query, self.candidates)
        if not found:
            return [], float("-inf")
        scores = np.asarray(self.scorer([(query, self.chunks[h.index].text) for h in found]), dtype=float)
        order = np.argsort(-scores, kind="stable")[:k]
        hits = []
        for j in order:
            hit = Hit(found[j].index, float(scores[j]))
            hit.first_stage_score = found[j].score
            hits.append(hit)
        return hits, max(h.score for h in found)

    def scores(self, query):
        out = np.full(len(self.chunks), -np.inf)
        for h in self.search(query, self.candidates):
            out[h.index] = h.score
        return out


def cross_encoder_scorer(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    return lambda pairs: model.predict(pairs)


RERANK_CANDIDATES = 10
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def build_production_retriever(encoder, chunks, faq_aliases, chunk_aliases, scorer=None, use_faiss=True):
    """
    The retriever the chat will use (system E of scripts/experiment_retrieval.py, see reports/kb_retrieval_final.md):
    dense search over chunk text + Hinglish aliases, top RERANK_CANDIDATES re-ordered by a cross-encoder.
    Pass `scorer=False` to skip the reranker (first stage only, e.g. if the model cannot be loaded).
    """
    first = build_kb_retriever(encoder, chunks, faq_aliases, use_faiss=use_faiss, chunk_aliases=chunk_aliases)
    if scorer is False:
        return first
    return RerankedRetriever(first, scorer or cross_encoder_scorer(RERANK_MODEL), chunks, RERANK_CANDIDATES)


def retrieve(retriever, chunks, query, k=4):
    """-> [(Chunk, score)], best first."""
    return [(chunks[h.index], h.score) for h in retriever.search(query, k)]


def corpus_stats(chunks):
    words = np.array([c.n_words for c in chunks]) if chunks else np.array([0])
    return {
        "chunks": len(chunks),
        "docs": len({c.doc_id for c in chunks}),
        "min_words": int(words.min()), "median_words": int(np.median(words)), "max_words": int(words.max()),
        "total_words": int(words.sum()),
    }
