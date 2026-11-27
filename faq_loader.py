"""
Read the FAQ PDF and split it into question-answer pairs.

Separate from app.py (no Streamlit) so it can be tested.

Expected PDF format (see scripts/build_faq_pdf.py):
    Section: Some Heading
    1. Q: question?   A: answer
    2. Q: ...
"""

import re

from PyPDF2 import PdfReader


def clean_text(text):
    """Lowercase and collapse whitespace (used for user queries)."""
    return re.sub(r"\s+", " ", text.lower())


# One FAQ = from "N. q:" up to the next "N. q:", the next "section:" or the end.
# Requiring "q:" (not just "q") stops an answer like "fee of 500. quick ..."
# from being cut in half.
_FAQ_PATTERN = re.compile(
    r"(\d+\.\s*q:.*?a:.*?)(?=\d+\.\s*q:|section:|$)", re.DOTALL | re.IGNORECASE
)


def read_pdf_text(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def parse_faq_pairs(text):
    """
    Return the FAQ chunks found in `text`, original case kept so answers read
    properly ("Swiggy", "UPI"). The embedding model ignores case anyway.
    """
    return [m.strip() for m in _FAQ_PATTERN.findall(re.sub(r"\s+", " ", text))]


def load_faq_pairs(path):
    return parse_faq_pairs(read_pdf_text(path))


def split_question_answer(faq_text):
    """Split one chunk like '3. q: ... a: ...' into (question, answer)."""
    match = re.search(r"\d+\.\s*q:\s*(.*?)\s*a:\s*(.*)", faq_text, re.DOTALL | re.IGNORECASE)
    if match:
        question = re.sub(r"\s+", " ", match.group(1)).strip()
        answer = re.sub(r"\s+", " ", match.group(2)).strip()
        return question, answer
    return "", re.sub(r"\s+", " ", faq_text).strip()
