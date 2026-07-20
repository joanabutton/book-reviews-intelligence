# 05 — Processed data EDA and dataset fitness assessment

**Date:** 2026-07-17

## What we did

Built `notebooks/02_eda_processed_data.ipynb` to analyse the output of the curated pipeline from [04](04-curated-titles-and-edition-merging.md) — shape, dtypes, `describe()`, nulls, per-title breakdowns, rating distributions, and review-text length, for both `data/processed/book_stats.csv` and `reviews_selected.csv`. Then checked the result against `project_brief.md` (the assignment brief) to judge whether this is a good dataset for the required NLP techniques before moving on to `src/ner.py`.

## Key findings from the notebook

- `reviews_selected.csv`: 9,035 rows × 17 columns (~15 MB), `review_id` unique, 6 distinct `title_id`s, 21 raw `book_id`s merged down to those 6 titles across 15 distinct `edition_title`s — confirms `collapse_to_canonical_titles()` merged editions as intended, with no unrelated title slipping in.
- Per-title review counts (matching `book_stats.csv` exactly): Harry Potter and the Sorcerer's Stone 3,664; The Lord of the Rings 1,862; A Feast for Crows 1,828; Alice's Adventures in Wonderland 713; The Wonderful Wizard of Oz 594; The Lion, the Witch and the Wardrobe 374.
- Rating distributions skew positive for 5 of the 6 titles; *A Feast for Crows* is the one visibly polarised title (rating_std 1.39, mean 3.36) — the only title in this set with real mixed-opinion texture.
- `review_text` length varies by title, giving a first read on how much material each title will offer the downstream NER/keyword-extraction/sentiment stages.

## Dataset fitness assessment (against `project_brief.md`)

**Verdict: good fit, proceed.**

- Satisfies the brief's "use of real data" requirement directly (real Amazon reviews, real bookshop use case).
- Volume is sufficient for the required techniques (NER, keyword extraction, aspect tagging, sentiment analysis) — these apply pretrained models per-review/per-sentence and don't need thousands of documents; even the smallest title (Narnia, 374 reviews) has ample material. `review_text` runs long (mean ~822 characters per the raw-data EDA), well suited to aspect-level analysis (reviewers write about plot/characters/writing style/pacing).
- Coherent framing for the presentation: all 6 titles are flagship fantasy/children's classics, telling one clean comparison story rather than a grab-bag of unrelated books.
- *A Feast for Crows*'s genuine polarisation gives the sentiment stage something interesting to surface, rather than six variations of "everyone loves this book."

**Caveats to name explicitly on the "Limitations" slide, not let surface as a surprise later:**
- **Uneven volume across titles** — Harry Potter (3,664 reviews) has ~10x Narnia (374) or Wizard of Oz (594). Per-book reports won't be equally rich or statistically robust; Narnia's aspect/sentiment breakdown rests on a much thinner sample.
- **Skewed-positive sentiment concentration** — 5 of 6 titles skew heavily positive, so most of the dataset's "mixed opinion" material is concentrated in one book (A Feast for Crows), not spread evenly across the set.

## Outcome

No changes made to the pipeline as a result of this check — proceeding to `src/ner.py` with the current 6-title processed dataset as-is, limitations noted above carried forward into the presentation materials.
