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

TODO (team): implement the functions below once the shared data schema
(see README "Shared Data Schema") is agreed.
"""


def load_raw_reviews(raw_dir: str = "data/raw"):
    """Load the raw Kaggle CSV(s) from `raw_dir` into a DataFrame."""
    raise NotImplementedError


def clean_reviews(df):
    """Basic cleaning: drop nulls/duplicates, normalise text fields, etc."""
    raise NotImplementedError


def select_titles(df, top_n: int = 5):
    """
    Group by book title, compute review_count and rating_std per title,
    and return the top `top_n` titles ranked by high volume + high
    rating_std (polarised ratings).
    """
    raise NotImplementedError


def filter_to_selected_titles(df, selected_titles):
    """Filter the full dataset down to only the selected titles."""
    raise NotImplementedError


def save_processed(df, processed_dir: str = "data/processed"):
    """Save the filtered dataset to `processed_dir`."""
    raise NotImplementedError


if __name__ == "__main__":
    raw = load_raw_reviews()
    cleaned = clean_reviews(raw)
    titles = select_titles(cleaned)
    filtered = filter_to_selected_titles(cleaned, titles)
    save_processed(filtered)
