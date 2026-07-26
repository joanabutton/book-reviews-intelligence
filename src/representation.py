"""
representation.py
=================

Purpose
-------
Stage 3 of the NLP workflow taught in class: Text Representation (Feature
Engineering) -- turning pre-processed text into the numerical form models
consume. The lecture covers three approaches in escalating order:

    Bag-of-Words  ->  TF.IDF  ->  Word Embeddings

This module implements the first two. The third arrives later in the
pipeline via KeyBERT (`keyword_extraction.py`) and the transformer
sentiment model, which are embedding-based by construction.

Why this earns its place in the pipeline
----------------------------------------
This is not a box-ticking step. TF-IDF here is a genuine *baseline* for
keyword extraction: it produces top terms per book that can be set side
by side with KeyBERT's embedding-derived keywords over the same six
books. That comparison is the lecture's own Part 1 -> Part 2 arc
(Bag-of-Words vs Word Embeddings) made concrete on this project's data,
and it gives the presentation a real result rather than an assertion --
a sparse count-based method and a dense semantic one, disagreeing in
ways that can be shown and explained.

Document granularity
--------------------
Each *book* is one document, not each review. Six documents in total.
That is the right unit because the question being asked is "what
distinguishes how readers talk about this book from the other five",
which is exactly what IDF rewards: terms frequent in one book's reviews
and rare across the rest. Treating each review as a document would
instead surface terms that distinguish individual reviewers, which is
not useful for a staff-pick report.

A measured caveat worth reporting, not hiding
---------------------------------------------
With only six documents, IDF has very little to work with. A term
appearing in all six books gets idf = log(6/6) + 1 = 1, i.e. no penalty
at all, so generic review vocabulary ("book", "read", "one", "good")
would otherwise survive into every title's top terms. Separately, a term
appearing in only ONE of the six documents gets the maximum possible IDF
weight, which means a book's own title/author words ("harry", "potter",
"rowling") mathematically dominate that book's column -- a review saying
"Harry Potter" is not a finding, since every review of it will say so.
`top_terms_per_title` below filters both failure modes out via
`utils.REVIEW_BOILERPLATE_STOPWORDS` (generic, same list `keyword_extraction.py`
and `ner.py` use) and a per-title title/author exclude set (see
`utils.title_author_stopwords`) -- this is the same "corpus-specific
stopword" fix the Text Processing guide's own worked example illustrates
(Gerard Salton's surname dominating a ranking until a second stopword
pass was applied), just automated per-book instead of hand-picked once.
Name the underlying IDF limitation on the Limitations slide regardless;
it is also a fair reason to expect KeyBERT to outperform this baseline.

Input
-----
`review_text_normalized` from `text_processing.py` -- lowercased,
stopword-stripped, lemmatized. TF-IDF needs that normalization, since
otherwise "Book", "book" and "books" become three separate features. See
the two-track discussion in `text_processing.py`'s module docstring.

Usage
-----
    python src/representation.py
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from utils import REVIEW_BOILERPLATE_STOPWORDS, build_title_author_stopwords, term_is_excluded

# Unigrams and bigrams. The study guide's stated motivation for n-grams is
# capturing context that single words miss -- its example being "not good",
# a bigram whose meaning is the opposite of its parts. That matters directly
# for a project whose downstream stage is sentiment.
NGRAM_RANGE = (1, 2)

# Drop terms appearing in fewer than 2 of the 6 book-documents. With so few
# documents, min_df=1 lets one-off typos and single reviewers' idiosyncratic
# phrasing into the vocabulary.
MIN_DF = 2


def build_documents(reviews: pd.DataFrame, text_col: str = "review_text_normalized") -> pd.DataFrame:
    """
    Collapse reviews into one document per book.

    Returns a frame of `title_id, title, authors, document` where
    `document` is every normalized review for that title concatenated.
    `authors` is carried through (not just `title`) so
    `top_terms_per_title` can build each book's title/author exclude set
    without a second join back to `reviews`.
    """
    return (
        reviews.groupby("title_id", observed=True)
        .agg(
            title=("title", "first"),
            authors=("authors", "first"),
            document=(text_col, lambda s: " ".join(s.fillna("").astype(str))),
        )
        .reset_index()
    )


def build_dtm(documents: pd.DataFrame, use_tfidf: bool = True):
    """
    Build the document-term matrix described in the study guide.

    `use_tfidf=False` gives raw Term Frequency weighting (the guide's
    second weighting scheme) instead of TF.IDF (its third) -- kept so the
    two can be compared directly, which is the point the guide makes about
    why IDF is needed at all.

    Returns `(matrix, vectorizer)`.
    """
    vectorizer_cls = TfidfVectorizer if use_tfidf else CountVectorizer
    vectorizer = vectorizer_cls(ngram_range=NGRAM_RANGE, min_df=MIN_DF)
    matrix = vectorizer.fit_transform(documents["document"])
    return matrix, vectorizer


def describe_sparsity(matrix) -> dict:
    """
    Report vocabulary size, matrix shape, and sparsity percentage.

    The guide spends real time on the sparse-matrix problem -- "for any
    realistic sized corpus, the matrix will be too large to store" -- and
    a measured figure from this project's own corpus makes that concrete
    on a slide instead of quoting the lecture's hypothetical 500K x 1M.
    """
    n_docs, n_terms = matrix.shape
    total = n_docs * n_terms
    stored = matrix.nnz
    return {
        "documents": n_docs,
        "vocabulary": n_terms,
        "cells": total,
        "non_zero": stored,
        "sparsity_pct": 100.0 * (1 - stored / total) if total else 0.0,
    }


def top_terms_per_title(matrix, vectorizer, documents: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """
    Extract the n highest-weighted, non-self-referential terms for each
    book.

    Walks each book's ranking from the top, skipping any term matching
    `REVIEW_BOILERPLATE_STOPWORDS` (generic review vocabulary, same
    across all books) or that book's own title/author words (via
    `build_title_author_stopwords` -- e.g. "harry"/"potter"/"rowling" for
    Harry Potter), so the reported top-n are genuinely distinctive rather
    than the label of the book being reviewed. See the module docstring's
    "measured caveat" section for why unfiltered TF-IDF surfaces exactly
    these terms by construction, not by accident.

    Returns `title_id, title, term, score, rank` -- deliberately the same
    shape as the keywords table `keyword_extraction.py` produces
    (`title_id, review_id, keyword, score, rank`, aggregated to title
    level), so the TF-IDF baseline and the KeyBERT output can be joined
    and compared directly.
    """
    terms = vectorizer.get_feature_names_out()
    dense = matrix.toarray()
    title_author_map = build_title_author_stopwords(documents)

    rows = []
    for i, row in enumerate(dense):
        title_id = documents.loc[i, "title_id"]
        exclude = REVIEW_BOILERPLATE_STOPWORDS | title_author_map.get(title_id, set())

        rank = 0
        for idx in row.argsort()[::-1]:
            if row[idx] <= 0:
                break
            term = terms[idx]
            if term_is_excluded(term, exclude):
                continue
            rank += 1
            rows.append(
                {
                    "title_id": title_id,
                    "title": documents.loc[i, "title"],
                    "term": term,
                    "score": float(row[idx]),
                    "rank": rank,
                }
            )
            if rank >= n:
                break

    return pd.DataFrame(rows, columns=["title_id", "title", "term", "score", "rank"])


if __name__ == "__main__":
    processed_dir = Path("data/processed")
    reviews = pd.read_csv(processed_dir / "reviews_selected.csv")

    if "review_text_normalized" not in reviews.columns:
        raise SystemExit("review_text_normalized missing -- run `python src/text_processing.py` first (Stage 2).")

    print(f"Stage 3 -- Text Representation over {len(reviews):,} reviews")

    documents = build_documents(reviews)
    matrix, vectorizer = build_dtm(documents, use_tfidf=True)

    stats = describe_sparsity(matrix)
    print(f"\n  Document-term matrix: {stats['documents']} documents x {stats['vocabulary']:,} terms")
    print(f"  Non-zero cells: {stats['non_zero']:,} of {stats['cells']:,}")
    print(f"  Sparsity: {stats['sparsity_pct']:.1f}%")

    top_terms = top_terms_per_title(matrix, vectorizer, documents, n=20)
    for title, group in top_terms.groupby("title", sort=False):
        print(f"\n  {title}")
        print(f"    {', '.join(group['term'].head(15))}")

    top_terms.to_csv(processed_dir / "tfidf_top_terms.csv", index=False)
    print(f"\n  wrote {processed_dir / 'tfidf_top_terms.csv'}")
