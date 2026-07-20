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
An earlier version of this pipeline selected titles statistically (high
review_count + high rating_std, i.e. "popular but polarised"). That
approach was rejected: rating_std alone can't distinguish a book that's
divisive on literary merit from one that's divisive because it's a
political/ideological polemic, and it surfaced the latter. See the
README's "Title selection" section for the full rationale.

The pipeline now compares six named, well-known titles instead (see
CURATED_TITLE_GROUPS): Harry Potter and the Sorcerer's Stone, The Lord
of the Rings, A Feast for Crows (A Song of Ice and Fire, Book Four —
the only book in that series present in this dataset), Alice's
Adventures in Wonderland, The Wonderful Wizard of Oz, and The Lion, the
Witch and the Wardrobe.

For each title, all hand-verified same-text editions (different
binding/print run, not a different work) are merged into one canonical
title_id via `collapse_to_canonical_titles()`, rather than picking a
single edition — this matters because several of these titles' reviews
are heavily fragmented across editions (e.g. The Lord of the Rings has
7 separate boxed-set editions in the raw data). That merge turned up a
data-quality wrinkle: many of those "different editions" turned out to
carry duplicate copies of the *same* reviews (same user_id + review_time)
under different ISBNs/Ids, so `collapse_to_canonical_titles()`
deduplicates on (title_id, user_id, review_time) after merging — without
that, Alice's Adventures in Wonderland would show ~7,600 reviews instead
of the real ~713.

This is a deliberately scoped prototype (6 titles), not an attempt to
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

from text_processing import process_reviews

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

# Hand-picked, verified against both raw files: canonical title -> exact
# raw Title strings that are genuinely the same text (different binding/
# print run), not a different work. Excludes companion guides, coloring/
# activity books, movie tie-ins, calendars, sourcebooks, study guides,
# other-language editions, and bind-ups that combine multiple stories
# (e.g. "Alice ... and Through the Looking-Glass" is two stories, not one).
CURATED_TITLE_GROUPS = {
    "Harry Potter and the Sorcerer's Stone": [
        "Harry Potter and The Sorcerer's Stone",
    ],
    "The Lord of the Rings": [
        "The Lord Of The Rings THREE VOLUME BOXED SET (The Fellowship Of The Ring, The Return of The King, The Two towers)",
        "The Lord of the Rings (3 Volume Set)",
        "The Lord of the Rings Trilogy: Three Volumes in Slipcase",
        "The Lord of the Rings - Boxed Set",
        "The Lord of the Rings Trilogy (The Fellowship of the Ring, The Two Towers, The Return of the King, I, II, III)",
        "The Lord of the Rings Trilogy 3 Volumes",
        "The Lord of the Rings Box Set",
    ],
    "A Feast for Crows (A Song of Ice and Fire, Book Four)": [
        "A Feast for Crows (A Song of Ice and Fire, Book Four)",
    ],
    "Alice's Adventures in Wonderland": [
        "Alice's Adventures in Wonderland",
        "Alice in Wonderland",
        'Alice"s Adventures in Wonderland',
        "Alice in Wonderland (Tell tales)",
        "Alice's Adventures in Wonderland (Aladdin Classics)",
        "Lewis Carroll's Alice in Wonderland",
    ],
    "The Wonderful Wizard of Oz": [
        "The Wonderful Wizard of Oz",
        "The Wonderful Wizard of Oz (Oxford World's Classics)",
        "The Wonderful Wizard of Oz (Lrs Large Print Heritage Series)",
        "Wizard of Oz",
        "The Wonderful Wizard of Oz (Troll Illustrated Classics)",
    ],
    "The Lion, the Witch and the Wardrobe": [
        "The Lion, the Witch and the Wardrobe",
        "The Lion, the Witch and the Wardrobe: A Story for Children",
        "The Chronicles of Narnia: The Lion, The Witch and the Wardrobe (Collector's Edition)",
        "The Lion, the Witch and the Wardrobe (Chronicles of Narnia, 1)",
        "Lion, the Witch, and the Wardrobe",
        "Lion, the Witch and the Wardrobe",
        "The Lion, the Witch and the Wardrobe Read-Aloud Edition (Narnia)",
    ],
}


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
    Clean and key the raw reviews at the *record* level.

    Note the scope: this is row-level tidying (deduplication, id generation,
    column splitting/renaming) and deliberately does NOT touch the characters
    inside `review_text`. Text cleaning -- HTML entities, contractions,
    sentence-boundary repair, tokenization, normalization -- is Stage 2 of the
    taught workflow and lives in `src/text_processing.py`, which runs after
    this function in the pipeline below.

    Per the README's cleaning rules:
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


def filter_to_curated_editions(df: pd.DataFrame, groups: dict[str, list[str]] = CURATED_TITLE_GROUPS) -> pd.DataFrame:
    """Filter cleaned reviews down to just the exact editions listed in `groups`."""
    all_editions = {edition for editions in groups.values() for edition in editions}
    missing = all_editions - set(df["title"])
    if missing:
        raise ValueError(f"CURATED_TITLE_GROUPS editions not found in cleaned reviews: {missing}")
    return df[df["title"].isin(all_editions)].reset_index(drop=True)


def collapse_to_canonical_titles(df: pd.DataFrame, groups: dict[str, list[str]] = CURATED_TITLE_GROUPS) -> pd.DataFrame:
    """
    Collapse each curated title's hand-picked same-text editions into a
    single canonical title_id/title. The original per-edition title
    survives as `edition_title`.

    Reissued box sets/omnibus editions turned out to share near-identical
    review counts because Amazon (and this scrape) lists them separately
    under multiple ISBNs/Ids even though they're the same underlying
    reviews -- e.g. the 7 Lord of the Rings boxed-set editions' ~1,860
    rows each collapse to ~1,862 distinct reviews total, not ~13,000. So
    after collapsing, rows sharing (title, user_id, review_time) are
    deduplicated, keeping one copy.
    """
    df = df.copy()
    title_to_canonical = {edition: canonical for canonical, editions in groups.items() for edition in editions}
    df["edition_title"] = df["title"]
    df["title"] = df["title"].map(title_to_canonical)
    df["title_id"] = df["title"].map(_title_id)
    df = df.sort_values("edition_title").drop_duplicates(subset=["title_id", "user_id", "review_time"], keep="first")
    return df.reset_index(drop=True)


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


def save_processed(
    reviews: pd.DataFrame,
    book_stats: pd.DataFrame,
    sentences: pd.DataFrame | None = None,
    processed_dir: str = "data/processed",
) -> None:
    """Save the filtered reviews, title-selection stats, and sentence table to `processed_dir`."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(out_dir / "reviews_selected.csv", index=False)
    book_stats.to_csv(out_dir / "book_stats.csv", index=False)
    if sentences is not None:
        sentences.to_csv(out_dir / "sentences.csv", index=False)


if __name__ == "__main__":
    # Stage 1 -- Data Acquisition
    raw_reviews = load_raw_reviews()
    metadata = load_book_metadata()

    cleaned = clean_reviews(raw_reviews)
    curated_editions = filter_to_curated_editions(cleaned)
    curated_editions = join_book_metadata(curated_editions, metadata)
    curated = collapse_to_canonical_titles(curated_editions)

    book_stats = compute_book_stats(curated)

    # Stage 2 -- Text Processing (see src/text_processing.py)
    print(f"Stage 2 -- Text Processing over {len(curated):,} reviews")
    curated, sentences = process_reviews(curated)

    save_processed(curated, book_stats, sentences)
