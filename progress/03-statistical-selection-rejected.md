# 03 — Statistical title selection, rejected

**Date:** 2026-07-17

## The original approach

`select_titles()` picked titles by two purely statistical signals: `review_count` (volume) and `rating_std` (rating dispersion, as a proxy for "polarised"). Filtered to titles with a minimum review count, then took the top N by `rating_std` — the idea being "popular but polarised" books make richer material for a staff-pick report than uniformly-loved ones.

## What went wrong

At a low review-count floor (50), the selection surfaced:

- *Unfit for Command: Swift Boat Veterans Speak Out Against John Kerry*
- *How to Talk to a Liberal (If You Must)*
- *Created to Be His Help Meet*
- *Fascinating Womanhood*
- *Love You Forever*

**Rejected — not the kind of books the bookshop wants to feature.** The statistics worked as designed, but `rating_std` can't distinguish *why* opinion is split. Four of these are political/ideological advocacy books — reviewers rate 5 or 1 stars based on agreement with the politics, not literary merit. That's a very different, much less useful "polarised" than the report is meant to capture. Raising the review-count floor to 500 (fewer, higher-volume candidates) didn't fix the underlying problem, just changed which fringe/advocacy titles won.

## Why we couldn't just filter by genre

We considered filtering to `categories` containing "fiction" genres before ranking. This didn't work: `categories` in `books_data.csv` is a coarse, mostly single-value Google Books/Library-of-Congress-style subject heading, not a genre taxonomy. Harry Potter, for instance, is tagged only `['Juvenile Fiction']` — a literal "fantasy" substring search misses it (and most other fantasy titles) entirely, while pulling in unrelated noise like `'Fantasy football (Game)'`.

## Decision

Abandoned algorithmic/statistical title discovery entirely. Moved to a **curated, named comparison set** instead — see [04](04-curated-titles-and-edition-merging.md).
