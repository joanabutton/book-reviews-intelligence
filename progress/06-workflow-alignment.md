# 06 — Aligning the pipeline with the taught NLP workflow

**Date:** 2026-07-20

## What prompted this

Before starting `src/ner.py` (the next step after [05](05-processed-data-eda-and-fitness-assessment.md)), we audited the project against the five study guides in `class-notes/` rather than against `project_brief.md` alone.

All five guides state the **same canonical six-stage workflow**, repeated verbatim in three of them — it is the spine of the course:

> **1. Data Acquisition → 2. Text Processing → 3. Text Representation → 4. Neural NLP → 5. NLP Tasks → 6. Evaluation**

The brief reinforces it: objective #1 is *"Apply the full NLP workflow, from data acquisition through **text processing and representation** to task-level modelling"*, and the Data requirement says the solution *"must include a basic NLP pipeline covering the studied workflow"*.

## Audit result: 3 of 6 stages were implemented

| Stage | Status before |
|---|---|
| 1 · Data Acquisition | ✅ Solid |
| 2 · Text Processing | ❌ Absent |
| 3 · Text Representation | ❌ Absent |
| 4 · Neural NLP | ✅ Planned |
| 5 · NLP Tasks | ✅ Strongest area |
| 6 · Evaluation | ❌ Absent |

Stages 2, 3 and 6 were missing from the code *and* from the plan — the README's 7-step pipeline overview never mentioned them, and the task-division table assigned no owner to any.

**The naming trap that hid this:** `data_prep.py::clean_reviews()` reads like Stage 2 but is not. It does record-level work — dedup, `review_id` generation, splitting `review/helpfulness`, renaming columns — and never touches the characters inside `review_text`. A grep across `src/` and both notebooks for tokenize / stopword / lemmat / stem / lowercase / spacy / nltk / TfidfVectorizer returned **zero hits**.

## The blocking finding

Measured on `reviews_selected.csv` (9,035 rows), the raw text carried:

| Artifact | Reviews | % |
|---|---|---|
| **Missing space at a sentence boundary** (`"...spotlight.Loved it!"`) | **3,118** | **34.5%** |
| Contractions (`don't`, `I've`) | 5,976 | 66.1% |
| HTML entities (`&quot;`, `&amp;`) | 649 | 7.2% |
| ALL-CAPS words (4+ chars) | 1,477 | 16.3% |

The first is not cosmetic. Our aspect-tagging design keys on `sentence_text`, so per-aspect sentiment depends on sentence splitting. Without repair, a third of reviews mis-split and two sentences — carrying two different aspects — silently merge into one. The Text Processing guide flags exactly this ("not trivial due to the use of the full stop character"). This would have quietly corrupted the project's headline feature, and it would have been very hard to spot in the output.

## What we built

**`src/text_processing.py` (Stage 2)** — the guide's exact chain: cleaning → sentence splitting → tokenization → normalization.

Two output columns, not one, because the two consumers need opposite things — which is the guide's own point that processing steps depend on the use case (its example: don't strip emojis before sentiment analysis):

- `review_text_clean` — cleaning only, natural casing kept → transformers, spaCy NER, KeyBERT, LLM
- `review_text_normalized` — + lowercase, stopwords removed, lemmatized → TF-IDF

Aggressive normalization *degrades* transformers (pretrained on natural text, own subword tokenizer), but TF-IDF needs it or `Book`/`book`/`books` become three features. Lemmatization over stemming follows the guide's own argument that a lemma is always a real word where a stem may not be (`happy` → `happi`); the Snowball stemmer is kept behind a flag so both can be shown.

**Bug caught during implementation:** the `contractions` library also expands texting slang (`u` → `you`), which turned `U.S.A.` into `YOU.S.A.`. 11% of reviews contain dotted acronyms, and the authors of these six books are **J.R.R. Tolkien, C.S. Lewis and G.R.R. Martin** — precisely the entities `ner.py` is meant to extract. `_protect_acronyms()` masks them before expansion and restores them after.

**`src/representation.py` (Stage 3)** — TF-IDF document-term matrix, one document per book (6 documents). Not a box-tick: it is a real keyword baseline to set against KeyBERT's embedding-based output over the same six books, making the lecture's Bag-of-Words → Word Embeddings arc concrete on our own data. Unigrams + bigrams, per the guide's `"not good"` motivation.

**`src/evaluation.py` (Stage 6)** — precision/recall/F1 against star ratings as ground truth (4-5 → positive, 3 → neutral, 1-2 → negative). No annotation needed; 9,035 labelled examples for free.

## Results worth putting on slides

**Stage 2** — 3,118 boundary defects → 0; HTML entities 649 → 0; URLs 3 → 0. 71,446 sentences extracted from 9,035 reviews (mean 7.9 each).

A second defect variant turned up during verification: `"...really)If I had..."`, a closing bracket rather than a period before the capital, in a further 268 reviews. The repair pattern was widened to cover it, with a guard so that names like `d'Artagnan` are not split into `d' Artagnan`. Two residuals were checked and left alone deliberately: remaining apostrophe forms are all *possessives* (`Tolkien's`, `Harry's`), which must not be expanded, and the three remaining `&…;` strings (`&paste;`, `&w;`) are not real HTML entities.

**Stage 3** — 6 documents × 47,735 terms, 54.8% sparse. Top terms are strongly book-specific: `narnia, wardrobe, aslan, lucy, edmund` / `tolkien, rings` / `alice, wonderland, carroll` / `martin, feast` / `oz, baum, dorothy` / `harry potter, rowling`.

**Stage 3 limitation, worth naming rather than hiding** — with only six documents, IDF barely bites: a term appearing in all six gets `log(6/6) + 1 = 1`, no penalty, so generic vocabulary (`book`, `read`, `good`) survives into every list alongside the distinctive terms. This is a consequence of the document granularity, and it illustrates *why* IDF exists by showing what happens when there aren't enough documents for it to work. It is also a fair reason to expect KeyBERT to beat this baseline.

**Stage 6** — gold distribution is **82.2% positive / 10.1% negative / 7.7% neutral**. A majority-class baseline therefore scores **0.822 accuracy at 0.301 macro-F1**. This is the single most useful number the evaluation stage produced: it means accuracy is a misleading headline for this dataset and macro-F1 is the honest one. The real sentiment model has to clear 0.301, not 0.822.

Caveat to carry to the Limitations slide: the star rating is a *proxy* label. A 5-star review can contain negative sentences, so model/label disagreement is not purely model error.

## Also changed

- `clean_reviews()` docstring now states explicitly that it is *record* cleaning, not text cleaning, and points to `text_processing.py`.
- README pipeline overview restructured as the six taught stages, each naming the file that implements it; task-division table gained owners for the new modules (text-processing/representation is flagged as **blocking every other track**); schema section documents `sentences.csv`, `tfidf_top_terms.csv`, and the two new text columns.
- `requirements.txt` gained `nltk` and `contractions`, plus a note on `python -m spacy download en_core_web_sm`.

## Still open

- **POS tagging / chunking is not used anywhere.** It received the largest single share of Lesson 1 Part 2, and the guide's worked examples (extracting `<Verb><Noun>` complaint patterns from call transcripts; noun-phrase chunks like *"the little yellow dog"*) are almost exactly our rule-based aspect tagging. Building aspect rules over spaCy noun-phrase chunks rather than bare keyword matching would apply a heavily-taught technique we currently skip, and would likely tag better. Decide when `sentiment.py` is picked up.
- Stage 6 currently reports the baseline only; re-run it once `sentiment.py` writes `data/processed/sentiment.csv`.
