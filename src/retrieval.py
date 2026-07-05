#!/usr/bin/env python3
"""
retrieval.py — Lightweight RAG Retrieval from Maintenance Manuals.

Uses TF-IDF vectorization + cosine similarity (scikit-learn) to find
the most relevant manual section for a given issue description.

This is the retrieval layer of the MRO Copilot's RAG pipeline.
In production, this could be swapped for a dense-embedding retriever
(e.g. Sentence-BERT + FAISS), but TF-IDF is sufficient for the PoC
given the small manual corpus.
"""

import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANUAL_PATH = os.path.join(
    ROOT, "data", "manuals", "engine_maintenance_manual.md"
)


def _load_and_chunk_manual(path: str) -> list[dict]:
    """
    Parse the markdown manual into sections.

    Splits on '## Section' headings and returns a list of
    {section_title, section_text} dicts.
    """
    with open(path, "r") as f:
        content = f.read()

    # Split on markdown H2 headings that start with "## Section"
    raw_sections = re.split(r"(?=^## Section)", content, flags=re.MULTILINE)

    chunks = []
    for section in raw_sections:
        section = section.strip()
        if not section.startswith("## Section"):
            continue  # skip preamble / header

        # Extract title (first line) and body (rest)
        lines = section.split("\n")
        title = lines[0].lstrip("# ").strip()
        body_lines = [
            line.strip()
            for line in lines[1:]
            if line.strip() and not line.strip().startswith("---")
        ]
        body = " ".join(body_lines)

        if body:
            chunks.append({"section_title": title, "section_text": body})

    return chunks


def retrieve_relevant_section(issue_text: str) -> dict:
    """
    Find the manual section most relevant to the given issue text.

    Uses TF-IDF vectorization over manual chunks and ranks by
    cosine similarity against the query issue string.

    Parameters
    ----------
    issue_text : str
        The issue description (e.g. from trust_check output).

    Returns
    -------
    dict
        {
            "section_title": str,
            "section_text": str,
            "similarity_score": float,
        }
    """
    chunks = _load_and_chunk_manual(MANUAL_PATH)

    if not chunks:
        return {
            "section_title": "N/A",
            "section_text": "No manual sections found.",
            "similarity_score": 0.0,
        }

    # Build corpus: manual sections + the query
    corpus = [chunk["section_text"] for chunk in chunks]
    corpus.append(issue_text)

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),   # unigrams + bigrams for better phrase matching
        max_features=500,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # Cosine similarity: query (last row) vs all sections
    query_vec = tfidf_matrix[-1]
    section_vecs = tfidf_matrix[:-1]
    similarities = cosine_similarity(query_vec, section_vecs).flatten()

    # Best match
    best_idx = similarities.argmax()
    best_chunk = chunks[best_idx]

    return {
        "section_title": best_chunk["section_title"],
        "section_text": best_chunk["section_text"],
        "similarity_score": round(float(similarities[best_idx]), 4),
    }


# ── smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    import sys

    # Add parent to path so we can import trust_check
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from trust_check import check_record_trust

    # Get the demo unit's trust issues
    trust_result = check_record_trust(42)

    print("=" * 60)
    print("  AeroSight — Manual Retrieval Test (Demo Unit 42)")
    print("=" * 60)

    for i, issue in enumerate(trust_result["issues"]):
        print(f"\n{'─' * 60}")
        print(f"  Issue {i + 1}: {issue[:80]}...")
        print(f"{'─' * 60}")

        result = retrieve_relevant_section(issue)
        print(f"  Retrieved : {result['section_title']}")
        print(f"  Similarity: {result['similarity_score']}")
        print(f"  Excerpt   : {result['section_text'][:120]}...")
