# 01 — Raw data EDA and shared schema

**Date:** 2026-07-17

## What we did

Explored the two raw Kaggle files in `notebooks/01_eda_raw_data.ipynb`:
- `Books_rating.csv` — 3,000,000 reviews
- `books_data.csv` — 212,404 book metadata records

Goal: confirm dtypes/nulls/join feasibility, and settle a shared data schema the whole team could build on (`README.md` → "Shared data schema").

## Key findings

- **`Id` (book edition identifier) is not unique per title.** 221,998 distinct `Id`s vs. only 212,403 distinct `Title`s — different editions (hardcover/paperback/audiobook) of the same book get different `Id`s. This matters because the original schema draft assumed `book_id` (`Id`) was "stable, unique per title," which is false.
- Title-based join between the two raw files is clean: 100% of titles in `Books_rating.csv` match exactly in `books_data.csv`.
- Data quality issues to handle in cleaning: 8,774 exact duplicate rows, 71,758 rows where the same user reviewed the same edition more than once, `review/helpfulness` "0/0" meaning "no votes" not a ratio of 0, `publishedDate` needing year-only extraction, `authors`/`categories` being stringified Python lists.

## Decision

Because the goal is a report *per book title*, not per ISBN edition, we introduced a generated **`title_id`** (canonical, normalized-title key) as the primary join key across all pipeline stages, instead of the raw `Id`. `book_id` (raw `Id`) is kept only for traceability. This was a deliberate choice over keeping `book_id` as the primary key, made explicitly to avoid fragmenting a popular title's reviews across its editions.

## Outcome

`README.md`'s "Shared data schema" section was rewritten to reflect all of the above, and committed to `main` along with the EDA notebook.
