**Date:** 2026-07-26

## What was wrong

Reported directly against the dashboard: for every book, TF-IDF top terms, KeyBERT keywords, and the NER cast/places word cloud were all dominated by two kinds of uninformative word, not genuine findings.

For *Harry Potter and the Sorcerer's Stone*:

- **TF-IDF**: `book, harry, read, potter, harry potter, rowling, one, good, series, like`
- **KeyBERT**: `potter, harry potter, harry, book, books, rowling, read, reading, read book, potter sorcerer`
- **NER top entities**: `Harry Potter, J.K. Rowling, Harry, Hogwarts, Ron, ...`

## Root cause

None of the three modules filtered anything beyond generic English stopwords (nltk's list, sklearn's `"english"`). Two separate failure modes, same underlying gap:

1. **Book self-reference.** A Harry Potter review saying "Harry Potter" is not a finding — every review of it will say so. TF-IDF makes this worse by construction: with only 6 book-documents, a word appearing in just one gets the *maximum possible* IDF weight, so a book's own title/author words mathematically dominate its column.
2. **Generic review boilerplate.** "book", "read", "reading", "one", "good", "series" appear in nearly every review of every book — the exact "corpus-specific stopword" problem the Text Processing study guide's own worked example describes (Gerard Salton's own surname dominating a term-frequency ranking until a second, corpus-specific stopword pass was applied on top of the generic list). This project hit the textbook case.

## The fix

New shared module, `src/utils.py`:

- `REVIEW_BOILERPLATE_STOPWORDS` — a small fixed list of generic review vocabulary, shared by all three consumers.
- `title_author_stopwords(title, authors)` — tokenizes one book's own title + author into an exclude set. Includes naive singular/plural variants both ways, because `representation.py`'s vocabulary is *lemmatized* ("Rings" in the title vs. lemma "ring" in the text) while `keyword_extraction.py`'s is not — without this, "ring" (from *The Lord of the Rings*) and "crow" (from *A Feast for Crows*) both still leaked through undetected on the first pass.
- `term_is_excluded(term, exclude_words)` — a unigram or bigram is excluded if **any** constituent word matches, so "harry potter" and "read book" are caught even though the two-word phrase isn't itself listed.

Applied per module:

- **`representation.py`** — `top_terms_per_title` walks each book's TF-IDF ranking, skipping excluded terms, until *n* genuinely distinctive terms are collected (not just the top *n* before filtering).
- **`keyword_extraction.py`** — passes a per-book `stop_words` list to KeyBERT instead of `"english"`. Stronger than filtering the output afterwards: KeyBERT's internal `CountVectorizer` drops stopword tokens *before* forming n-grams, so "harry potter" never exists as a candidate phrase at all. A second, defensive filter re-checks the aggregation step too, in case any KeyBERT-internal step (its MMR diversity re-selection) ever bypasses the upstream filter.
- **`ner.py`** — `top_entities_by_title` takes an optional per-title exclude map and drops entities that are entirely the book's own title/author words, keeping genuinely distinctive ones (Hogwarts, Hagrid, Ron).

## Performance bug found while verifying

While regenerating the outputs to check the fix, `keyword_extraction.py`'s `__main__` turned out to run the full 9,035-review corpus through KeyBERT **twice** (once for `keywords.csv`, once again from scratch inside `extract_keywords_per_book`), one review at a time. Measured: ~1.46s/review unbatched — roughly **3.7 hours per pass**, ~7-8 hours total.

Fixed by batching per book (KeyBERT accepts a list of documents and batches the sentence-transformer encoding step — measured ~0.245s/review at batch size 1,000) and computing per-review keywords **once**, reused for both outputs. The real regeneration took **~24 minutes**.

Also added unbuffered, flush=True progress printing per book — a lesson carried over from an earlier long run in this project (`sentiment.py`'s first corrected run was silent for 3h22 because Python buffers piped stdout, making a working job indistinguishable from a hung one for its entire duration).

## Verified (all six books, not just Harry Potter)

| | Before | After |
|---|---|---|
| TF-IDF (Harry Potter) | book, harry, read, potter, harry potter, rowling, one, good, series, like | child, hogwarts, world, character, go, think, find, make, year, wizard |
| KeyBERT (Harry Potter) | potter, harry potter, harry, book, books, rowling, read, reading | hogwarts, wizard, wizardry, recommend, children, characters, hogwarts school, movie, adventure, magic |
| NER top entities (Harry Potter) | Harry Potter, J.K. Rowling, Harry, Hogwarts, ... | Hogwarts, Ron, Hagrid, Dursleys, Dudley, Hermione, Wizardry, Jim Dale, Quidditch |

Also specifically re-checked LOTR ("ring" correctly dropped after the plural fix) and *A Feast for Crows* ("crow" correctly dropped) — the two cases the naive first version of the exclude-set logic missed.

Streamlit's `AppTest` harness: all six books render, zero exceptions, against the regenerated CSVs.

## Outcome

Fix committed on `fix/keyword-title-self-reference`, PR #13. Touches `src/utils.py` (new), `src/representation.py`, `src/keyword_extraction.py`, `src/ner.py`, and regenerates `tfidf_top_terms.csv`, `keywords.csv`, `keywords_by_book.csv`, `entities_top_by_title.csv`.
