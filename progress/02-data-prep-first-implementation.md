# 02 — data_prep.py first implementation

**Date:** 2026-07-17

## What we did

Implemented the five stubbed functions in `src/data_prep.py` (`load_raw_reviews`, `clean_reviews`, `select_titles`, `filter_to_selected_titles`, `save_processed`), following the schema from [01](01-raw-data-eda-and-schema.md), and ran it end-to-end against the full 3M-row raw file.

## Bug found and fixed

First run crashed: `AttributeError: 'float' object has no attribute 'encode'` while generating `review_id`. Root cause: `.astype(str)` on a pandas categorical column (`User_id`, which is ~18.7% null) leaves missing values as a float `NaN`, not the string `"nan"` — so string concatenation silently produced `NaN` for ~19% of rows, and hashing that `NaN` crashed. Fixed by `.fillna("NA")` before concatenating.

## First output

Ran cleanly, produced `data/processed/reviews_selected.csv` and `book_stats.csv` using the (at the time) statistical selection logic — see [03](03-statistical-selection-rejected.md) for what came out and why it was rejected.
