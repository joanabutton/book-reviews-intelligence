# 07 — Project summary, how to run it, and the key issues found so far

**Date:** 2026-07-20

A consolidated view of everything decided and built across milestones [01](01-raw-data-eda-and-schema.md)–[06](06-workflow-alignment.md), written so it can be read on its own — for the slide deck, the video script, or bringing a teammate up to speed. The individual milestone files hold the detail.

---

## 1 · Where the project stands against the taught workflow

The course's six-stage workflow (stated in `class-notes/`, repeated verbatim in three of the five study guides) is the structure the pipeline now follows. **Four of six stages are implemented; two are not yet written.**

| # | Stage | File | Status |
|---|---|---|---|
| 1 | Data Acquisition | `src/data_prep.py` | ✅ **Done** — Kaggle dataset, record cleaning, 6-title curation, edition merging |
| 2 | Text Processing | `src/text_processing.py` | ✅ **Done** — cleaning → sentence splitting → tokenization → normalization |
| 3 | Text Representation | `src/representation.py` | ✅ **Done** — TF-IDF document-term matrix, top terms per book |
| 4 | Neural NLP | spaCy · KeyBERT · transformers · LLM | ⛔ **Not yet** — the libraries are chosen and in `requirements.txt`, but nothing calls them |
| 5 | NLP Tasks | `ner.py`, `keyword_extraction.py`, `sentiment.py`, `llm_report.py` | ⛔ **Not yet** — all four are stubs that raise `NotImplementedError` |
| 6 | Evaluation | `src/evaluation.py` | ⚠️ **Harness done, awaiting stage 5** — metrics work and the baseline is measured, but there are no model predictions to score yet |

Stages 4 and 5 are the same body of work: stage 4 is the *class of models* used, stage 5 is the *tasks* they perform. Implementing `ner.py` (spaCy), `keyword_extraction.py` (KeyBERT), `sentiment.py` (transformers) and `llm_report.py` (LLM) closes both at once, and unblocks the final half of stage 6.

**What this means for the deadline:** the foundation is complete and the data is ready, but the part of the project a viewer actually *sees* — entities, keywords, sentiment, the generated report, and the Streamlit demo — is still to be built. That is where the remaining effort belongs.

---

## 2 · How to run the pipeline

### Do I need to run `data_prep.py`?

**Usually no.** `data/processed/` is committed to git, so a fresh clone already has the prepared data and can go straight to stage 3. You need to run it in three situations:

1. **You changed the curation** — added or removed a title in `CURATED_TITLE_GROUPS`, or changed a cleaning rule.
2. **You are reproducing the project from scratch** — e.g. demonstrating in the video that it runs end-to-end.
3. **You are a teammate who needs to regenerate the data** — `data/raw/` is gitignored (2.8 GB), so this requires downloading the Kaggle dataset first.

It is the slow step: it reloads a 2.8 GB CSV. Stage 2 alone can be re-run against the already-processed data in about 2.5 minutes with `python src/text_processing.py`, which is the right command while iterating on text cleaning.

### Run order

```bash
# One-off setup
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Stages 1 + 2  (slow: needs data/raw/, reloads 2.8 GB)
python src/data_prep.py
#   ...or, if data/processed/ already exists, stage 2 only (~2.5 min):
python src/text_processing.py

python src/representation.py    # Stage 3  -> tfidf_top_terms.csv
python src/evaluation.py        # Stage 6  -> metrics (baseline only until stage 5 lands)
```

Each stage reads the previous stage's output file, so the order matters, but they are separate commands — you do not have to re-run stage 1 to redo stage 3.

### Do I need to run the notebooks?

**No.** `notebooks/` is exploration only, never pipeline code — this is stated in the README's folder structure and has been the convention since milestone 01. The notebooks record *how* the schema and title-selection decisions were reached; they produce no file the pipeline consumes.

Two caveats worth knowing:

- `02_eda_processed_data.ipynb` is now **stale**. It analysed `reviews_selected.csv` before stage 2 existed, so it knows nothing about `review_text_clean`, `review_text_normalized`, or `sentences.csv`. Re-run it only if you want updated charts for the slides.
- Neither notebook needs to run for the pipeline or the demo to work.

---

## 3 · The most important problems found, and how they were solved

Ordered by how much damage each would have caused if missed.

### 3.1 · Duplicate reviews hidden across editions — inflated counts by up to 10×

*(milestone [04](04-curated-titles-and-edition-merging.md))*

**Problem.** The same review appears under multiple ISBNs/`Id`s when a book is listed as several editions. The 7 *Lord of the Rings* boxed-set listings summed to ~13,000 rows but held only ~1,862 distinct reviews. *Alice's Adventures in Wonderland* would have reported **~7,600 reviews instead of the real 713**.

**Why it mattered.** Every per-book statistic — review counts, rating means, and later the sentiment distribution — would have been silently wrong, and wrong in a way that looks entirely plausible on a slide.

**Solution.** `collapse_to_canonical_titles()` deduplicates on `(title_id, user_id, review_time)` after merging editions.

### 3.2 · No text processing at all — 34.5% of reviews would have mis-split

*(milestone [06](06-workflow-alignment.md))*

**Problem.** Nothing in the pipeline touched the characters inside `review_text`. Measured on the 9,035-review sample: **3,118 reviews (34.5%) were missing the space at a sentence boundary** (`"...spotlight.Loved it!"`), plus 5,976 with contractions and 649 with HTML entities.

**Why it mattered.** This was a blocking defect, not a cosmetic one. Aspect tagging keys on `sentence_text`, so per-aspect sentiment depends on sentence splitting working. A third of reviews would have mis-split, silently merging two sentences — carrying two *different* aspects — into one. It would have quietly corrupted the project's headline feature and been very hard to notice in the output.

**What hid it.** A naming trap: `clean_reviews()` in `data_prep.py` *reads* like text cleaning but is record-level work (dedup, id generation, column splitting). Its docstring now says so explicitly.

**Solution.** `src/text_processing.py`, implementing the guide's exact four-step chain. Result: 3,118 → **0** boundary defects, 649 → 0 HTML entities, 71,446 sentences extracted.

### 3.3 · Contraction expansion corrupted the authors' names

*(milestone [06](06-workflow-alignment.md))*

**Problem.** The `contractions` library also expands texting slang (`u` → `you`), which turned `U.S.A.` into `YOU.S.A.`. 11% of reviews contain dotted acronyms.

**Why it mattered.** The authors of these six books are **J.R.R. Tolkien, C.S. Lewis and G.R.R. Martin** — precisely the entities `ner.py` exists to extract. Contraction expansion is genuinely needed (66% of reviews), so simply skipping it was not an option.

**Solution.** `_protect_acronyms()` masks dotted acronyms with placeholders before expansion and restores them afterwards. `u should read it` still correctly becomes `you should read it`.

### 3.4 · Statistical title selection surfaced political polemics

*(milestone [03](03-statistical-selection-rejected.md))*

**Problem.** Selecting titles by `review_count` + `rating_std` ("popular but polarised") returned *Unfit for Command*, *How to Talk to a Liberal*, and similar. The statistics worked exactly as designed; `rating_std` simply cannot distinguish "divisive on literary merit" from "divisive because it is a political polemic".

**Compounding problem.** The obvious fix — filter by the `categories` field — turned out to be unusable: it holds a coarse single-value Google Books subject heading, so Harry Potter is tagged only `['Juvenile Fiction']` and a literal "fantasy" search misses most fantasy while pulling in `'Fantasy football (Game)'`.

**Solution.** Abandon algorithmic discovery; compare six named, well-known titles chosen by hand. This sidesteps both problems and gives the presentation a coherent story.

### 3.5 · Accuracy is a trap on this dataset

*(milestone [06](06-workflow-alignment.md))*

**Problem.** The gold label distribution derived from star ratings is **82.2% positive / 10.1% negative / 7.7% neutral**. A model that predicts "positive" unconditionally scores **0.822 accuracy** — at **0.301 macro-F1**.

**Why it matters.** Reporting "82% accurate" on a slide would be technically true and completely meaningless; the examiner would likely spot it. This is the single most useful number the evaluation stage produced.

**Solution.** `evaluation.py` always prints the majority-class baseline next to the model and reports macro-F1 as the headline. **The sentiment model has to clear 0.301, not 0.822.**

### 3.6 · Book `Id` is per-edition, not per-title

*(milestone [01](01-raw-data-eda-and-schema.md))*

**Problem.** `Id` in `Books_rating.csv` is an ISBN/ASIN identifying an *edition*: 221,998 distinct `Id`s against 212,403 distinct titles. Aggregating on it would scatter a title's reviews across its hardcover/paperback/audiobook listings.

**Solution.** A generated `title_id` (normalised title, hashed) is the canonical key everywhere downstream; `book_id` is retained for traceability only.

### 3.7 · Smaller issues, resolved

| Issue | Resolution |
|---|---|
| Second boundary-defect variant `"...really)If"` (268 reviews) | Widened the repair pattern, with a guard so `d'Artagnan` is not split into `d' Artagnan` |
| `review/helpfulness` `"0/0"` in 885,732 rows | Treated as *no votes* (NaN), not a ratio of 0 |
| `publishedDate` formats inconsistent | Extract `published_year` by regex rather than full date parsing |
| `authors`/`categories` are stringified Python lists | Parsed with `ast.literal_eval` |
| Residual apostrophes after cleaning | Checked — all **possessives** (`Tolkien's`), correctly left alone |
| Residual `&paste;` `&w;` strings | Checked — not real HTML entities, correctly left alone |

---

## 4 · Known limitations to state openly on the Limitations slide

Naming these is worth more marks than hoping nobody asks.

- **Uneven volume across titles.** Harry Potter has 3,664 reviews; Narnia has 374 (~10×). Per-book reports will not be equally rich, and Narnia's aspect breakdown rests on a much thinner sample.
- **Sentiment is concentrated, not spread.** Five of six titles skew heavily positive; nearly all the mixed-opinion material sits in *A Feast for Crows* (rating_std 1.39, mean 3.36).
- **IDF barely works with six documents.** A term appearing in all six gets `log(6/6) + 1 = 1` — no penalty — so generic vocabulary (`book`, `read`, `good`) survives into every title's top terms alongside the distinctive ones (`aslan`, `tolkien`, `dorothy`). A consequence of the chosen document granularity, and a fair reason to expect KeyBERT to beat this baseline.
- **Star ratings are a proxy label, not gold.** A 5-star review can contain negative sentences, so model/label disagreement in stage 6 is not purely model error.
- **The dataset ends in 2013.** *A Game of Thrones*, *A Clash of Kings*, *A Storm of Swords* and *A Dance with Dragons* are absent entirely; *A Feast for Crows* (book 4) is the only Song of Ice and Fire title present and must be labelled as such, not as "the Game of Thrones series".
- **Amazon reviews are a proxy for general reader sentiment**, not a model of Amazon's marketplace. The bookshop use case is independent of the data source.

---

## 5 · Open items

1. **Build stages 4 + 5** — `ner.py`, `keyword_extraction.py`, `sentiment.py`, `llm_report.py`. This is the critical path; everything else is ready and waiting for it.
2. **Re-run `python src/evaluation.py`** once `sentiment.py` writes `data/processed/sentiment.csv`, to score the model against the 0.301 macro-F1 baseline.
3. **Consider POS tagging / chunking for aspect tagging.** It received the largest share of Lesson 1 Part 2, and the guide's `<Verb><Noun>` complaint-extraction example is almost exactly our rule-based aspect tagging. Building aspect rules over spaCy noun-phrase chunks rather than bare keyword matching would apply a heavily-taught technique the project currently skips entirely — and would likely tag better.
4. **Decide whether `reviews_selected.csv` should stay in git.** Stage 2 added two text columns and the file grew from 9.3 MB to **20 MB**; with `sentences.csv` (9.3 MB) the repo now carries ~30 MB of generated data, and every re-run commits a fresh copy. Options: keep it (simple, teammates need no Kaggle account), or gitignore the generated files and require `data_prep.py` to be run.
5. **Assign the three non-code deliverables** — slide deck, demo video, and the working Streamlit link. Still unassigned; they do not fall to any track by default.
6. **Re-run `02_eda_processed_data.ipynb`** if updated charts are wanted for the slides — it predates stage 2.
