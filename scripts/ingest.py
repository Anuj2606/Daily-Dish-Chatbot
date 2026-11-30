"""
Rebuild the knowledge base from knowledge/*.md and The-Daily-Dish-FAQ.pdf, and check it.

    python scripts/ingest.py

Writes data/kb_chunks.jsonl (open it: this is exactly what the model will be allowed to read) and prints statistics.
Exits non-zero if a document is malformed or a chunk breaks the rules, so it can run in CI.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import knowledge_base as kb  # noqa: E402
from faq_loader import load_faq_pairs  # noqa: E402

OUTPUT = ROOT / "data" / "kb_chunks.jsonl"


def problems(chunks, max_words):
    found = []
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        found.append("duplicate chunk ids")
    for c in chunks:
        if not c.text.strip():
            found.append(f"{c.chunk_id}: empty")
        if c.kind == "doc" and c.n_words > max_words:
            found.append(f"{c.chunk_id}: {c.n_words} words > {max_words}")
    return found


def main():
    try:
        chunks = kb.build_chunks(faq_pairs=load_faq_pairs(str(ROOT / "The-Daily-Dish-FAQ.pdf")))
    except ValueError as error:
        print("INGEST FAILED:", error)
        return 1
    issues = problems(chunks, kb.DEFAULT_MAX_WORDS)
    if issues:
        print("INGEST FAILED:\n  " + "\n  ".join(issues))
        return 1
    kb.save_chunks(chunks, OUTPUT)
    stats = kb.corpus_stats(chunks)
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {stats['chunks']} chunks from {stats['docs']} sources "
          f"(words per chunk: min {stats['min_words']}, median {stats['median_words']}, max {stats['max_words']})")
    for doc_id in sorted({c.doc_id for c in chunks}):
        mine = [c for c in chunks if c.doc_id == doc_id]
        print(f"  {doc_id:22s} {len(mine):3d} chunks, {sum(c.n_words for c in mine):4d} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
