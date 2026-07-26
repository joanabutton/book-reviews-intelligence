"""
keyword_extraction.py
=======================
Keyword/keyphrase extraction over review text (via KeyBERT) to
surface the terms and themes readers use most when discussing a book.

Owner: feature/keyword-extraction

Book self-reference and generic review boilerplate
-----------------------------------------------------
KeyBERT's own `stop_words="english"` only removes generic function words
(the, a, is) -- it has no way to know "harry"/"potter"/"rowling" are this
book's own title/author, or that "book"/"read"/"reading"/"series" are
near-universal review vocabulary rather than a finding about THIS book.
Left unfiltered, per-review keyword extraction returns exactly those
words as top candidates for nearly every review, which then dominates
the per-book aggregation in `extract_keywords_per_book` purely by
frequency.

Fixed by passing a *custom* stop_words list per book -- sklearn's generic
English list, `utils.REVIEW_BOILERPLATE_STOPWORDS`, and that book's own
title/author words (`utils.title_author_stopwords`) -- instead of the
string "english". This is better than filtering the output afterwards:
sklearn's CountVectorizer (which KeyBERT uses internally to build n-gram
candidates) removes stopword tokens from the stream *before* forming
n-grams, so "harry potter" or "read book" never exist as candidate
phrases at all, rather than being generated and then discarded.

Batched per book, not one review at a time
---------------------------------------------
KeyBERT accepts a *list* of documents and batches the sentence-transformer
encoding step across them, which matters a great deal on CPU: one review
at a time measured ~1.46s/review (≈3.7 hours for this project's 9,035
reviews); batches of 1,000 measured ~0.245s/review (≈37 minutes). Batched
per BOOK rather than in fixed-size chunks, since each book needs its own
stop_words list (its own title/author words) and KeyBERT applies one
stop_words argument per batched call -- reviews from different books
can't share a call. The largest book (Harry Potter, 3,664 reviews) is
still just one call; sentence-transformers handles any further internal
chunking itself.

One pass, not two
--------------------
This used to call extract_keywords() over the full corpus TWICE: once
directly for keywords.csv, and again from scratch inside
extract_keywords_per_book(). extract_keywords_per_book now takes an
already-computed per-review result instead of recomputing it, halving
the runtime. The two previously used different top_n (10 vs 15) --
unified to top_n=15 for the single shared pass; since KeyBERT already
returns results ranked highest-score-first, a top-10 view is just the
first 10 rows of the top-15 result, so nothing downstream loses
information.
"""
import time

import pandas as pd
from keybert import KeyBERT
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from utils import REVIEW_BOILERPLATE_STOPWORDS, build_title_author_stopwords, term_is_excluded

# Per the project briefing: review_text_clean keeps natural casing and
# punctuation, which pretrained models like KeyBERT need. Never use
# review_text (raw) or review_text_normalized (stripped, for TF-IDF only).
TEXT_COL = "review_text_clean"

# Pinned explicitly rather than left to KeyBERT's default, so the model
# can't silently change between environments or library versions.
MODEL_NAME = "all-MiniLM-L6-v2"

_kw_model = None  # lazy-loaded so importing this module doesn't force a model download


def _get_model() -> KeyBERT:
    global _kw_model
    if _kw_model is None:
        _kw_model = KeyBERT(model=MODEL_NAME)
    return _kw_model


def extract_keywords(reviews: pd.DataFrame, top_n: int = 15,
                      text_col: str = TEXT_COL) -> pd.DataFrame:
    """Run keyword/keyphrase extraction per review, batched one book at a time.

    Each book gets its own stop_words list (generic English + review
    boilerplate + that book's own title/author words), built once per
    book rather than once per review.

    Returns one row per (review, keyword):
    title_id, review_id, keyword, score, rank
    """
    kw_model = _get_model()
    title_author_map = build_title_author_stopwords(reviews)

    total = len(reviews)
    done = 0
    started = time.time()
    rows = []

    for title_id, group in reviews.groupby("title_id", sort=False):
        exclude = list(ENGLISH_STOP_WORDS | REVIEW_BOILERPLATE_STOPWORDS | title_author_map.get(title_id, set()))
        texts = group[text_col].fillna("").astype(str).tolist()
        review_ids = group["review_id"].tolist()

        batch_results = kw_model.extract_keywords(
            texts,
            keyphrase_ngram_range=(1, 2),  # unigrams + bigrams, matches the TF-IDF baseline
            stop_words=exclude,
            top_n=top_n,
        )
        for review_id, keywords in zip(review_ids, batch_results):
            for rank, (keyword, score) in enumerate(keywords, start=1):
                rows.append({
                    "title_id":  title_id,
                    "review_id": review_id,
                    "keyword":   keyword,
                    "score":     round(float(score), 4),
                    "rank":      rank,
                })

        done += len(group)
        elapsed = time.time() - started
        rate = done / elapsed if elapsed else 0
        remaining = (total - done) / rate if rate else 0
        print(f"    {done:,}/{total:,} reviews ({done / total:.0%}) "
              f"| {rate:.1f}/s | ~{remaining / 60:.0f} min left", flush=True)

    return pd.DataFrame(rows)


def extract_keywords_per_book(reviews: pd.DataFrame, top_n: int = 15,
                               text_col: str = TEXT_COL,
                               per_review: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate per-review KeyBERT results into per-book rankings.

    NOTE: this used to concatenate every review of a title into one long
    string and run KeyBERT on that blob. That let n-grams form across
    review boundaries (the last word of one review + the first word of
    the next), producing artificial bigrams like "hogwarts fantastically"
    or "reading wizards" that don't correspond to real phrases anyone
    wrote, and it collapsed score variance since a single giant document
    yields many near-equally-close candidates.

    Instead, this aggregates the per-review results (each review a
    natural, self-contained unit of text) by frequency (how many reviews
    raised the term) and mean score across each book's reviews. Column is
    named 'term' (not 'keyword') to match tfidf_top_terms.csv for
    like-for-like comparison with representation.py's TF-IDF baseline.

    Pass `per_review` if it's already been computed (e.g. by the
    __main__ block, so the corpus isn't scanned twice) -- otherwise it's
    computed here via extract_keywords(), for standalone use.

    Defence in depth: extract_keywords() already excludes book
    self-reference and boilerplate before candidates are even formed, but
    this aggregation step re-checks every surviving term against the same
    per-book exclude set before ranking. Not redundant paranoia -- it
    protects against any KeyBERT-internal step (e.g. its MMR diversity
    re-selection) returning a candidate that bypassed the upstream
    stop_words filter for reasons specific to a library version, without
    silently trusting a third-party internal to be watertight.
    """
    if per_review is None:
        per_review = extract_keywords(reviews, top_n=top_n, text_col=text_col)
    title_author_map = build_title_author_stopwords(reviews)

    agg = (
        per_review.groupby(["title_id", "keyword"])
        .agg(score=("score", "mean"), freq=("keyword", "count"))
        .reset_index()
    )

    rows = []
    for title_id, group in agg.groupby("title_id"):
        exclude = REVIEW_BOILERPLATE_STOPWORDS | title_author_map.get(title_id, set())
        group = group[~group["keyword"].apply(lambda term: term_is_excluded(term, exclude))]
        top = group.sort_values(["freq", "score"], ascending=False).head(top_n)
        for rank, (_, r) in enumerate(top.iterrows(), start=1):
            rows.append({
                "title_id": title_id,
                "term":     r["keyword"],
                "score":    round(float(r["score"]), 4),
                "rank":     rank,
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    reviews = pd.read_csv("data/processed/reviews_selected.csv")

    print(f"Extracting keywords from {len(reviews):,} reviews (one pass, batched per book)...")
    per_review = extract_keywords(reviews)

    per_review_top10 = per_review[per_review["rank"] <= 10]
    per_review_top10.to_csv("data/processed/keywords.csv", index=False)
    print(f"Saved {len(per_review_top10):,} rows -> data/processed/keywords.csv")

    print("Aggregating per-book keywords (for TF-IDF comparison)...")
    per_book = extract_keywords_per_book(reviews, per_review=per_review)
    per_book.to_csv("data/processed/keywords_by_book.csv", index=False)
    print(f"Saved {len(per_book):,} rows -> data/processed/keywords_by_book.csv")

    print("\nSample of per-review results:")
    print(per_review_top10.head(10))
