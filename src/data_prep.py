"""
data_prep.py
============

Purpose
-------
Prepares the raw Amazon Books Reviews dataset for the rest of the NLP
pipeline: loading, cleaning, title selection, and filtering down to a
small, workable set of books for the prototype.

Dataset source
--------------
Amazon Books Reviews (Kaggle):
https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews

This dataset must be downloaded MANUALLY (it requires a Kaggle account
and API key — see https://www.kaggle.com/docs/api for setup) and placed
in `data/raw/` before running this script. It is not committed to git
because of its size (see .gitignore).

Why Amazon reviews?
--------------------
Amazon reviews are used here purely as a proxy for general reader
sentiment — a large, readily available source of real reader opinions
on specific titles. The bookshop use case has nothing to do with Amazon
as a retailer; we are not modelling Amazon's marketplace or customers.
Any bookshop could, in principle, plug in reviews from another source
(Goodreads, its own POS/loyalty data, etc.) and reuse this same pipeline.

Title selection logic (first analysis step)
--------------------------------------------
Small indie bookshops have limited shelf space, so the goal is to
surface titles that are *interesting* to feature — not just uniformly
loved books, but ones with enough signal and enough disagreement to make
a genuinely useful staff-pick report. The approach:

1. Group all reviews by book title.
2. For each title, compute:
   - `review_count`: total number of reviews (a proxy for popularity /
     how much material we have to work with).
   - `rating_std`: standard deviation of the star rating (a proxy for
     how polarised / mixed opinions are on that title).
3. Select the 3-5 titles that have BOTH a high review count AND a high
   rating standard deviation. These "polarised but popular" titles give
   richer, more nuanced material (mixed praise and criticism) than
   titles where everyone agrees — which makes for a more interesting
   and more demonstrably useful staff-pick report.
4. Filter the full dataset down to just the selected titles and save
   the result to `data/processed/` (small enough to track in git).

This is a deliberately scoped prototype (3-5 titles), not an attempt to
process the entire dataset — see the project README for the reasoning.

Usage
-----
Run this script after placing the raw Kaggle CSV(s) in `data/raw/`:

    python src/data_prep.py

Implements the shared data schema agreed in the README ("Shared data
schema"), validated against `notebooks/01_eda_raw_data.ipynb`. Key point
carried over from that schema: reviews are keyed on a generated
`title_id` (canonical, edition-independent), not the raw `Id` column,
since `Id` is per-edition and would fragment a title's reviews across
its hardcover/paperback/audiobook variants.
"""

import ast
import hashlib
import re
from pathlib import Path

import pandas as pd

RATING_DTYPES = {
    "Id": "category",
    "Title": "category",
    "Price": "float32",
    "User_id": "category",
    "profileName": "category",
    "review/helpfulness": "category",
    "review/score": "float32",
    "review/time": "int64",
    "review/summary": "str",
    "review/text": "str",
}

MIN_REVIEW_COUNT = 500


def _title_id(title: str) -> str:
    """Deterministic, edition-independent id from a normalised title."""
    normalized = re.sub(r"\s+", " ", str(title).strip().lower())
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()[:12]


def _parse_str_list(val):
    """authors / categories in books_data.csv are stringified Python lists, e.g. "['Fiction']"."""
    if pd.isna(val):
        return []
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [val]


def load_raw_reviews(raw_dir: str = "data/raw") -> pd.DataFrame:
    """Load Books_rating.csv from `raw_dir` with the validated low-memory dtypes."""
    return pd.read_csv(Path(raw_dir) / "Books_rating.csv", dtype=RATING_DTYPES)


def load_book_metadata(raw_dir: str = "data/raw") -> pd.DataFrame:
    """Load books_data.csv (title-level metadata) from `raw_dir`."""
    return pd.read_csv(Path(raw_dir) / "books_data.csv")


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and key the raw reviews per the README's cleaning rules:
    - drop exact duplicate rows
    - for repeat reviews by the same user on the same edition (Id, User_id),
      keep only the most recent by review/time
    - split review/helpfulness into num/denom, leaving "0/0" as NaN/NaN (no votes)
    - add title_id (canonical key) and review_id (stable, generated)
    - rename columns to the shared schema
    """
    df = df.drop_duplicates()
    df = df.sort_values("review/time")
    df = df.drop_duplicates(subset=["Id", "User_id"], keep="last")

    helpfulness = df["review/helpfulness"].astype(str).str.split("/", n=1, expand=True)
    df["helpfulness_num"] = pd.to_numeric(helpfulness[0], errors="coerce")
    df["helpfulness_denom"] = pd.to_numeric(helpfulness[1], errors="coerce")
    df.loc[df["helpfulness_denom"] == 0, ["helpfulness_num", "helpfulness_denom"]] = pd.NA

    df["review_time"] = pd.to_datetime(df["review/time"], unit="s")
    df["title_id"] = df["Title"].map(_title_id)

    # review_id: hash of (user, edition, timestamp), with a per-key cumcount
    # tiebreaker so distinct rows that share all three (e.g. two anonymous
    # reviews on the same book at the same second) still get distinct ids.
    # .astype(str) on a categorical leaves missing values as float NaN rather than
    # the string "nan", which breaks string concatenation below -- fillna first.
    key = (
        df["User_id"].astype(str).fillna("NA")
        + "|"
        + df["Id"].astype(str).fillna("NA")
        + "|"
        + df["review/time"].astype(str)
    )
    suffix = key.groupby(key).cumcount().astype(str)
    df["review_id"] = (key + "|" + suffix).map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()[:16])

    df = df.rename(
        columns={
            "Id": "book_id",
            "Title": "title",
            "User_id": "user_id",
            "profileName": "profile_name",
            "review/score": "rating",
            "review/summary": "review_summary",
            "review/text": "review_text",
        }
    )

    return df[
        [
            "title_id",
            "book_id",
            "review_id",
            "title",
            "user_id",
            "profile_name",
            "rating",
            "helpfulness_num",
            "helpfulness_denom",
            "review_time",
            "review_summary",
            "review_text",
        ]
    ].reset_index(drop=True)


def compute_book_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Group cleaned reviews by title_id and compute review_count, rating_mean, rating_std."""
    return (
        df.groupby("title_id", observed=True)
        .agg(
            title=("title", "first"),
            review_count=("rating", "size"),
            rating_mean=("rating", "mean"),
            rating_std=("rating", "std"),
        )
        .reset_index()
    )


def select_titles(book_stats: pd.DataFrame, top_n: int = 5) -> list[str]:
    """
    Select the top_n title_ids ranked by rating_std (polarisation), among
    titles with at least MIN_REVIEW_COUNT reviews and a defined std (i.e.
    at least 2 distinct ratings) -- "popular enough to matter, mixed enough
    to be interesting" per the README's title-selection rationale.

    MIN_REVIEW_COUNT=500 was chosen empirically: at a low floor (e.g. 50),
    niche/fringe titles with just enough reviews to qualify dominate the
    rating_std ranking purely from small-sample variance, crowding out
    genuinely popular-but-divisive books. 500 leaves ~488 candidate titles
    and surfaces books like "Unfit for Command" and "Love You Forever"
    instead.
    """
    candidates = book_stats[
        (book_stats["review_count"] >= MIN_REVIEW_COUNT) & book_stats["rating_std"].notna()
    ]
    return candidates.sort_values("rating_std", ascending=False)["title_id"].head(top_n).tolist()


def filter_to_selected_titles(df: pd.DataFrame, selected_title_ids: list[str]) -> pd.DataFrame:
    """Filter a title_id-keyed dataframe down to only the selected titles."""
    return df[df["title_id"].isin(selected_title_ids)].reset_index(drop=True)


def join_book_metadata(df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Join books_data.csv metadata (authors, categories, publisher, published_year) onto reviews by title."""
    metadata = metadata.rename(columns={"Title": "title"}).copy()
    metadata["authors"] = metadata["authors"].map(_parse_str_list)
    metadata["categories"] = metadata["categories"].map(_parse_str_list)
    metadata["published_year"] = pd.to_numeric(
        metadata["publishedDate"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    ).astype("Int64")

    metadata = metadata[["title", "authors", "categories", "publisher", "published_year"]]
    return df.merge(metadata, on="title", how="left")


def save_processed(reviews: pd.DataFrame, book_stats: pd.DataFrame, processed_dir: str = "data/processed") -> None:
    """Save the filtered reviews and title-selection stats to `processed_dir`."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(out_dir / "reviews_selected.csv", index=False)
    book_stats.to_csv(out_dir / "book_stats.csv", index=False)


if __name__ == "__main__":
    raw_reviews = load_raw_reviews()
    metadata = load_book_metadata()

    cleaned = clean_reviews(raw_reviews)
    book_stats = compute_book_stats(cleaned)
    selected_title_ids = select_titles(book_stats)

    filtered_reviews = filter_to_selected_titles(cleaned, selected_title_ids)
    filtered_reviews = join_book_metadata(filtered_reviews, metadata)
    filtered_stats = filter_to_selected_titles(book_stats, selected_title_ids)

    save_processed(filtered_reviews, filtered_stats)
