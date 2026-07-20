# 04 — Curated title selection and edition merging

**Date:** 2026-07-17

## The pivot

Instead of discovering titles algorithmically, compare named, well-known titles directly by hand-picking them — sidesteps both the polarisation problem and the genre-detection problem from [03](03-statistical-selection-rejected.md), since titles are picked by name, not ranked.

## Checking candidates against the actual data

Not every requested title turned out to exist in this dataset (a Kaggle scrape with reviews dated 1969–2013):

| Requested | Result |
|---|---|
| Harry Potter and the Sorcerer's Stone | ✅ present, high volume |
| The Lord of the Rings | ✅ present, high volume |
| Game of Thrones (A Game of Thrones, A Clash of Kings, etc.) | ❌ none present — only *A Feast for Crows* (book 4) exists, confirmed by direct search on both raw files, by title and by author ("George R.R. Martin") |
| Percy Jackson and the Lightning Thief | ❌ not present |
| A Court of Thorns and Roses | ❌ not present (published 2015, postdates this dataset's 2013 cutoff) |
| Alice's Adventures in Wonderland | ✅ present, good volume |
| The Wizard of Oz | ✅ present, good volume |
| The Lion, the Witch and the Wardrobe | ✅ present, good volume |

Final curated set: **6 titles** (Harry Potter and the Sorcerer's Stone, The Lord of the Rings, A Feast for Crows, Alice's Adventures in Wonderland, The Wonderful Wizard of Oz, The Lion the Witch and the Wardrobe).

## Editions: merge, don't cherry-pick

Each title's reviews are fragmented across many editions in the raw data (e.g. Lord of the Rings has 7 separate boxed-set listings). Rather than picking a single top-review edition, we merge every *genuinely same-text* edition (different binding/print run) into one title, while excluding editions that are a different product: companion guides, coloring/activity books, movie tie-ins, calendars, roleplaying sourcebooks, study guides, translations, and multi-story bind-ups (e.g. "Alice... and Through the Looking-Glass" is two stories, not one). Explicitly confirmed none of the candidate editions were DVDs or other non-book media, per a direct request to double-check.

## Data-quality finding: duplicate reviews across "editions"

While merging, we found several "different editions" are actually duplicate listings of the *same* reviews under different ISBNs — e.g. the 7 Lord of the Rings boxed-set editions summed to ~13,000 raw rows, but only ~1,862 were distinct reviews (same `user_id` + `review_time` repeated across up to 7 listings). Without catching this, Alice's Adventures in Wonderland would have shown ~7,600 reviews instead of the real 713. Fixed by deduplicating on `(title_id, user_id, review_time)` after merging editions, in `collapse_to_canonical_titles()`.

## Final numbers

| Title | Reviews | Rating mean | Rating std |
|---|---|---|---|
| Harry Potter and the Sorcerer's Stone | 3,664 | 4.69 | 0.77 |
| The Lord of the Rings | 1,862 | 4.56 | 1.00 |
| A Feast for Crows (A Song of Ice and Fire, Book Four) | 1,828 | 3.36 | 1.39 |
| Alice's Adventures in Wonderland | 713 | 4.23 | 1.10 |
| The Wonderful Wizard of Oz | 594 | 4.53 | 0.85 |
| The Lion, the Witch and the Wardrobe | 374 | 4.61 | 0.82 |

## Code changes

`src/data_prep.py`: replaced `select_titles()` (statistical ranking) and the interim exact-title-match version with `CURATED_TITLE_GROUPS` (canonical title → hand-verified list of same-text edition strings), `filter_to_curated_editions()`, and `collapse_to_canonical_titles()`. `data/processed/reviews_selected.csv` and `book_stats.csv` regenerated accordingly.
