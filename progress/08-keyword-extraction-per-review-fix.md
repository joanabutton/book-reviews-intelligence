**Date:** 2026-07-21

## The original approach

`extract_keywords_per_book()` in `keyword_extraction.py` was built to give a
per-book ranking of KeyBERT terms, comparable like-for-like with the TF-IDF
baseline in `representation.py` (both treat each of the 6 books as a single
document). To do that, it concatenated every review belonging to a title
into one long string, then ran `KeyBERT.extract_keywords()` once on that
string per book.

## What went wrong

Concatenating reviews with a simple `" ".join(...)` erases the sentence/
review boundary between them. `keyphrase_ngram_range=(1, 2)` builds n-grams
from the token sequence, so the last word of one review and the first word
of the next were treated as adjacent — producing bigrams that never existed
in any single review, e.g.:

- *"hogwarts fantastically"*
- *"experiences hogwarts"*
- *"reading wizards"*

This showed up clearly on the comparison chart for *Harry Potter and the
Sorcerer's Stone*: every top KeyBERT term was a bigram (no unigrams
survived), and every score was squeezed into a narrow 0.55–0.60 band —
a sign the candidates were all near-equally close to a diluted,
undifferentiated document embedding rather than reflecting real
distinctions in the text.

## The fix

`extract_keywords_per_book()` now reuses the existing per-review function
(`extract_keywords()`, which already ran correctly — one review at a time,
so n-grams never cross a review boundary) and aggregates its output per
book by frequency (how many reviews raised the term) and mean score,
instead of running KeyBERT on one giant concatenated blob:

```python
per_review = extract_keywords(reviews, top_n=top_n, text_col=text_col)
agg = (per_review.groupby(["title_id", "keyword"])
       .agg(score=("score", "mean"), freq=("keyword", "count"))
       .reset_index())
```

## Result

Re-running the pipeline (`python src/keyword_extraction.py`, full 9,035-review
dataset) and regenerating `comparison_chart_*.png` for all 6 books shows a
healthy mix of unigrams and bigrams again, and real score variance. For
*A Feast for Crows*, KeyBERT now surfaces `martin`, `series`, `characters`
alongside `feast crows` and `game thrones` — plausible terms, no
cross-review artifacts — with scores spread from ~0.30 to ~0.51.

Fix committed on `feature/keyword-extraction` (`6aec8d0`), PR reviewed by
Joana and merged into `main`.
