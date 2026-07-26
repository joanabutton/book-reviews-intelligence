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

Favouring multi-word phrases
--------------------------------
Two changes make KeyBERT's output visibly different from the TF-IDF
baseline (the point of running both -- Bag-of-Words vs. embeddings) --
rather than both converging on the same short list of generic unigrams
once boilerplate is excluded from both:

1. `keyphrase_ngram_range=(1, 3)` (was (1, 2)) lets genuinely coherent
   three-word phrases form, not just pairs.
2. KeyBERT's own MMR (maximal marginal relevance) re-selection is turned
   on (`use_mmr=True, diversity=0.4`), which penalises near-duplicate
   candidates -- previously this project's own top-terms lists for some
   titles were dominated by five near-identical variants of the same
   root word (e.g. Narnia's list included "chronicles narnia", "world
   narnia", "land narnia", "called narnia", "narnia children" -- one
   idea, five slots).
3. `rank_keywords()` (the per-book/per-subset aggregation) sorts by
   (frequency, word count, score) rather than (frequency, score) alone --
   a tie-break that prefers a two- or three-word phrase over a unigram
   when they were raised about equally often, which is what actually
   makes the reported list read as phrases rather than single words.

`rank_keywords()` is deliberately factored out as its own function
(rather than inlined in extract_keywords_per_book) so the Streamlit
dashboard's star-rating filter can call the exact same aggregation logic
over a FILTERED SUBSET of the already-computed keywords.csv -- no model
call needed to support the filter, since KeyBERT has already scored
every review once; filtering only changes which rows go into the
aggregation.
"""
import time

import pandas as pd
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


def _get_model() -> "KeyBERT":
    """
    Imports keybert (and its heavy transitive deps -- sentence-transformers,
    transformers, torch) here rather than at module level, so that
    `from keyword_extraction import rank_keywords` -- the only thing the
    deployed Streamlit dashboard's star-rating filter needs, a pure-pandas
    re-aggregation of already-scored keywords -- doesn't pull megabytes of
    ML libraries into memory on a server that never calls this function at
    all. Only the offline batch pipeline (this module's __main__) actually
    needs the model loaded.
    """
    global _kw_model
    if _kw_model is None:
        from keybert import KeyBERT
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
            keyphrase_ngram_range=(1, 3),  # unigrams through trigrams -- see module docstring
            stop_words=exclude,
            top_n=top_n,
            use_mmr=True,
            diversity=0.4,  # penalise near-duplicate candidates (e.g. "X narnia", "Y narnia", ...)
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


def rank_keywords(per_review: pd.DataFrame, top_n: int = 15,
                   title_author_map: dict | None = None) -> pd.DataFrame:
    """
    Aggregate a per-review keyword table into a ranked list, one ranking
    per title_id present in `per_review`.

    Takes ANY subset of the per-review table -- the whole corpus, one
    book, or (this is the point) a star-rating-filtered slice of one
    book's reviews -- since KeyBERT has already scored every review once;
    filtering which rows go into this aggregation needs no new model call.

    Ranks by (frequency desc, word count desc, mean score desc): frequency
    first (how many reviews raised the term), then a preference for
    multi-word phrases when frequency is comparable, then score to break
    remaining ties. See the module docstring for why the multi-word
    preference matters.

    Defence in depth: extract_keywords() already excludes book
    self-reference and boilerplate before candidates are even formed, but
    this re-checks every surviving term against the same exclude set
    before ranking -- protects against any KeyBERT-internal step (its MMR
    re-selection) returning a candidate that bypassed the upstream filter
    for reasons specific to a library version, without silently trusting
    a third-party internal to be watertight. `title_author_map` is
    optional so this can also rank a table with no title_id column at all
    (e.g. already restricted to a single book upstream).
    """
    agg = (
        per_review.groupby(["title_id", "keyword"])
        .agg(score=("score", "mean"), freq=("keyword", "count"))
        .reset_index()
    )
    agg["word_count"] = agg["keyword"].str.split().str.len()

    rows = []
    for title_id, group in agg.groupby("title_id"):
        if title_author_map is not None:
            exclude = REVIEW_BOILERPLATE_STOPWORDS | title_author_map.get(title_id, set())
            group = group[~group["keyword"].apply(lambda term: term_is_excluded(term, exclude))]
        top = group.sort_values(["freq", "word_count", "score"], ascending=False).head(top_n)
        for rank, (_, r) in enumerate(top.iterrows(), start=1):
            rows.append({
                "title_id": title_id,
                "term":     r["keyword"],
                "score":    round(float(r["score"]), 4),
                "rank":     rank,
            })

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
    natural, self-contained unit of text) via rank_keywords(). Column is
    named 'term' (not 'keyword') to match tfidf_top_terms.csv for
    like-for-like comparison with representation.py's TF-IDF baseline.

    Pass `per_review` if it's already been computed (e.g. by the
    __main__ block, so the corpus isn't scanned twice) -- otherwise it's
    computed here via extract_keywords(), for standalone use.
    """
    if per_review is None:
        per_review = extract_keywords(reviews, top_n=top_n, text_col=text_col)
    title_author_map = build_title_author_stopwords(reviews)
    return rank_keywords(per_review, top_n=top_n, title_author_map=title_author_map)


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
