"""
keyword_extraction.py
=======================
Keyword/keyphrase extraction over review text (via KeyBERT) to
surface the terms and themes readers use most when discussing a book.

Owner: feature/keyword-extraction
"""
import pandas as pd
from keybert import KeyBERT

# Per the project briefing: review_text_clean keeps natural casing and
# punctuation, which pretrained models like KeyBERT need. Never use
# review_text (raw) or review_text_normalized (stripped, for TF-IDF only).
TEXT_COL = "review_text_clean"


def extract_keywords(reviews: pd.DataFrame, top_n: int = 10,
                      text_col: str = TEXT_COL) -> pd.DataFrame:
    """Run keyword/keyphrase extraction per review.

    Returns one row per (review, keyword):
    title_id, review_id, keyword, score, rank
    """
    kw_model = KeyBERT()
    rows = []

    for _, review in reviews.iterrows():
        keywords = kw_model.extract_keywords(
            str(review[text_col]),
            keyphrase_ngram_range=(1, 2),  # unigrams + bigrams, matches the TF-IDF baseline
            stop_words="english",
            top_n=top_n,
        )
        for rank, (keyword, score) in enumerate(keywords, start=1):
            rows.append({
                "title_id":  review["title_id"],
                "review_id": review["review_id"],
                "keyword":   keyword,
                "score":     round(float(score), 4),
                "rank":      rank,
            })

    return pd.DataFrame(rows)


def extract_keywords_per_book(reviews: pd.DataFrame, top_n: int = 15,
                               text_col: str = TEXT_COL) -> pd.DataFrame:
    """Aggregate all reviews per title into a single document each.

    This treats each book as one document (6 documents total), the same
    way representation.py's TF-IDF baseline does — so the two can be
    compared like-for-like (Bag-of-Words vs. embeddings, per the brief).
    Column is named 'term' (not 'keyword') to match tfidf_top_terms.csv.
    """
    kw_model = KeyBERT()
    rows = []

    # Concatenate every review of a title into one long string.
    grouped = reviews.groupby("title_id")[text_col].apply(
        lambda texts: " ".join(str(t) for t in texts)
    )

    for title_id, full_text in grouped.items():
        keywords = kw_model.extract_keywords(
            full_text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=top_n,
        )
        for rank, (term, score) in enumerate(keywords, start=1):
            rows.append({
                "title_id": title_id,
                "term":     term,
                "score":    round(float(score), 4),
                "rank":     rank,
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    reviews = pd.read_csv("data/processed/reviews_selected.csv")

    # DEV MODE: stratified sample, ~35 reviews from each of the 6 books,
    # instead of the first 200 rows (which all belonged to a single book).
    # Built manually (not via groupby.apply) because newer pandas versions
    # drop the grouping column from inside .apply() by default.
    # Once results look good, switch this to the full "reviews" dataframe.
    sample_frames = []
    for title_id, group in reviews.groupby("title_id"):
        n = min(35, len(group))
        sample_frames.append(group.sample(n=n, random_state=42))
    reviews_sample = pd.concat(sample_frames, ignore_index=True)

    print(f"Extracting per-review keywords from {len(reviews_sample):,} reviews (sample)...")
    per_review = extract_keywords(reviews_sample)
    per_review.to_csv("data/processed/keywords.csv", index=False)
    print(f"Saved {len(per_review):,} rows -> data/processed/keywords.csv")

    print("Extracting per-book keywords (all 6 books, for TF-IDF comparison)...")
    per_book = extract_keywords_per_book(reviews)
    per_book.to_csv("data/processed/keywords_by_book.csv", index=False)
    print(f"Saved {len(per_book):,} rows -> data/processed/keywords_by_book.csv")

    print("\nSample of per-review results:")
    print(per_review.head(10))