# Book Reviews Intelligence: Helping Indie Bookshops Choose What to Shelf

An NLP pipeline that turns Amazon book reviews into quick, usable insight reports (e.g. staff-pick style summaries) to help small independent bookshops decide which titles to feature — demoed via a Streamlit prototype.

## Business framing

Independent bookshops have limited shelf space and no in-house data or analytics team, unlike large publishers or retailers who can run their own market research. This tool gives an indie bookshop a fast, evidence-based read on what readers actually think about a title — what they love, what they don't, and why — before committing scarce shelf space to it.

**Note on the data source:** Amazon reviews are used purely as a proxy for general reader sentiment, not because the bookshop use case involves Amazon as a retailer. The dataset is simply a large, accessible source of real reader opinions on specific titles; the same pipeline could in principle run on reviews from any source.

## Pipeline overview

Structured to mirror the **six-stage NLP workflow taught in the course** (see `class-notes/` — the same six stages are stated in the Data Acquisition, Text Processing, and Text Representation study guides, and in Lesson 1 Part 2). Each stage below names the file that implements it.

| # | Workflow stage | Implemented by | Status | What it does |
|---|---|---|---|---|
| 1 | **Data Acquisition** | `src/data_prep.py` | ✅ done | Load the Kaggle Amazon Books Reviews dataset, dedupe and key records, curate 6 titles, merge editions |
| 2 | **Text Processing** | `src/text_processing.py` | ✅ done | Cleaning → sentence splitting → tokenization → normalization |
| 3 | **Text Representation** | `src/representation.py` | ✅ done | TF-IDF document-term matrix per book; top terms as a keyword baseline |
| 4 | **Neural NLP** | spaCy · KeyBERT · transformers · OpenAI | ✅ done | Pretrained embedding/transformer models, used by stage 5 — see "Models used" below |
| 5 | **NLP Tasks** | `src/ner.py`, `src/keyword_extraction.py`, `src/sentiment.py`, `src/llm_report.py` | ✅ done | NER, keyword extraction, rule-based aspect tagging (classification), per-aspect sentiment, LLM staff-pick report |
| 6 | **Evaluation** | `src/evaluation.py` | ✅ done | Precision / recall / F1 against star ratings — macro-F1 0.548 vs a 0.301 majority baseline |

Then: **Streamlit prototype** (`app/streamlit_app.py`) — the "reading room" dashboard over every stage above.

All six stages are implemented and merged to `main`. See [`progress/07`](progress/07-summary-and-key-issues.md) for the full status and run instructions.

### Models used

Every pretrained model in the pipeline is pinned explicitly (as a named constant in its module), so a run is reproducible regardless of what a library's own default happens to be at install time.

| Stage | Task | Model | Pinned in |
|---|---|---|---|
| 3 · Representation | Keyword baseline | `TfidfVectorizer` (scikit-learn) — a statistical method, not a pretrained model | `src/representation.py` |
| 5 · NER | Entity extraction (characters, places, authors) | spaCy [`en_core_web_sm`](https://spacy.io/models/en#en_core_web_sm) | `src/ner.py` (`MODEL_NAME`) |
| 5 · Keywords | Keyphrase extraction | KeyBERT, embedding model [`all-MiniLM-L6-v2`](https://www.sbert.net/docs/pretrained_models.html) (sentence-transformers) | `src/keyword_extraction.py` (`MODEL_NAME`) |
| 5 · Sentiment | Aspect + overall sentiment | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (Hugging Face transformers) | `src/sentiment.py` (`MODEL_NAME`) |
| 5 · LLM report | Staff-pick synthesis | OpenAI `gpt-4o-mini` | `src/llm_report.py` (`MODEL`) |
| 6 · Evaluation | Metrics only | scikit-learn (`classification_report`, `f1_score`) — no model, scoring only | `src/evaluation.py` |

The LLM stage needs an `OPENAI_API_KEY` in a local `.env` (see `.env.example`) — never committed. Every other model downloads and caches automatically on first run.

### Stage 2 in detail — why it exists

`clean_reviews()` in `data_prep.py` is *record* cleaning (dedup, id generation, column splitting). It does not touch the characters inside `review_text`. Stage 2 is a separate module because the raw scraped text needs real work before anything downstream can trust it — measured on the 9,035-review sample:

| Artifact | Reviews affected |
|---|---|
| Missing space at a sentence boundary (`"...spotlight.Loved it!"`, `"...really)If"`) | **3,118 (34.5%)** |
| Contractions (`don't`, `I've`) | 5,976 (66.1%) |
| HTML entities (`&quot;`, `&amp;`) | 649 (7.2%) |

The first is blocking rather than cosmetic: aspect tagging keys on `sentence_text`, so a third of reviews would mis-split and silently merge two sentences — and their two different aspects — into one.

**Two text columns are produced, not one**, because the two consumers need opposite things (the Text Processing guide's own point that processing steps depend on the use case):

| Column | Processing | Consumed by |
|---|---|---|
| `review_text_clean` | cleaning only — natural casing and function words kept | transformers sentiment, spaCy NER, KeyBERT, LLM report |
| `review_text_normalized` | + lowercase, stopwords removed, lemmatized | TF-IDF / BoW (`representation.py`) |

Aggressive normalization degrades transformers (they are pretrained on natural text and bring their own subword tokenizer), but TF-IDF needs it or `Book`/`book`/`books` become three features.

## Folder structure

```
class-notes/    # Course study guides — the taught workflow this pipeline follows
data/
  raw/          # Downloaded Kaggle dataset — gitignored, never committed
  processed/    # Cleaned + filtered data (6 titles) — small, tracked in git
notebooks/      # Exploration only — not final pipeline code
progress/       # Chronological decision log
src/
  data_prep.py          # Stage 1 — acquisition, record cleaning, title selection
  text_processing.py    # Stage 2 — clean, sentence split, tokenize, normalize
  representation.py     # Stage 3 — TF-IDF document-term matrix, top terms
  ner.py                # Stage 5 — named entity recognition
  keyword_extraction.py # Stage 5 — keyword/keyphrase extraction
  sentiment.py          # Stage 5 — aspect tagging + sentiment (overall + per aspect)
  llm_report.py         # Stage 5 — LLM-generated staff-pick report
  evaluation.py         # Stage 6 — precision / recall / F1 vs star ratings
  utils.py              # Shared helpers
app/
  streamlit_app.py      # Streamlit prototype UI
slides/         # Presentation materials
video/          # Demo video materials
```

## Setup

```bash
git clone <repo-url>
cd book-reviews-intelligence
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Dataset

1. Download the **Amazon Books Reviews** dataset from Kaggle: https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews
   (requires a free Kaggle account and API key — see https://www.kaggle.com/docs/api).
2. Place the downloaded CSV(s) in `data/raw/`.
3. Run the data prep script:

```bash
python -m spacy download en_core_web_sm   # one-off, needed by stages 2 and 5
python src/data_prep.py                   # stages 1 + 2
python src/representation.py              # stage 3
python src/evaluation.py                  # stage 6
```

`data_prep.py` cleans the data, filters to the curated comparison set (see "Title selection" below), runs Stage 2 text processing, and writes `reviews_selected.csv`, `book_stats.csv`, and `sentences.csv` to `data/processed/`.

Stage 2 can also be re-run on its own against the already-processed reviews, which is much faster than reloading the 2.8 GB raw file:

```bash
python src/text_processing.py
```

## Scope

This is a deliberately scoped prototype comparing **6 named titles** (Harry Potter and the Sorcerer's Stone, The Lord of the Rings, A Feast for Crows, Alice's Adventures in Wonderland, The Wonderful Wizard of Oz, The Lion the Witch and the Wardrobe), by design — per the assignment brief's preference for a well-executed simple pipeline over an overextended, complex one. The goal is a clean, working end-to-end pipeline on a small, well-chosen sample, not full-dataset coverage.

## Title selection: rationale and status

### First approach — statistical selection, rejected

The original `select_titles()` picked titles using two purely statistical signals from `compute_book_stats()` — `review_count` (volume) and `rating_std` (rating dispersion, as a proxy for "polarised") — with no awareness of genre, subject matter, or content. It surfaced:

- *Unfit for Command: Swift Boat Veterans Speak Out Against John Kerry*
- *How to Talk to a Liberal (If You Must): The World According to Ann Coulter*
- *Created to Be His Help Meet*
- *Fascinating Womanhood*
- *Love You Forever*

**Rejected by the team — not the kind of books the bookshop wants to feature.** The statistics worked as designed, but `rating_std` doesn't distinguish *why* opinion is split: for four of these, the split is political/ideological (reviewers rate 5 or 1 stars based on agreement with the book's politics, not its literary merits), a very different and much less useful kind of "polarised" for a staff-pick report. We considered filtering by the `categories` field to restrict candidates to genre-appropriate fiction, but that field turned out to be a coarse, single-value Google Books subject heading rather than a genre taxonomy — Harry Potter, for instance, is tagged only `['Juvenile Fiction']`, and a literal "fantasy" search misses it and most other fantasy titles entirely while pulling in unrelated things like `'Fantasy football (Game)'`. Not usable for genre filtering.

### Current approach — curated comparison set, editions merged

Instead of discovering titles algorithmically, the pipeline compares six named, well-known titles directly — sidestepping both the polarisation and genre-detection problems, since the titles are picked by name, not ranked. `CURATED_TITLE_GROUPS` in `src/data_prep.py` holds them:

| Title | Reviews | Rating mean | Rating std |
|---|---|---|---|
| Harry Potter and the Sorcerer's Stone | 3,664 | 4.69 | 0.77 |
| The Lord of the Rings | 1,862 | 4.56 | 1.00 |
| A Feast for Crows (A Song of Ice and Fire, Book Four) | 1,828 | 3.36 | 1.39 |
| Alice's Adventures in Wonderland | 713 | 4.23 | 1.10 |
| The Wonderful Wizard of Oz | 594 | 4.53 | 0.85 |
| The Lion, the Witch and the Wardrobe | 374 | 4.61 | 0.82 |

**Known gap:** this dataset (scraped, reviews dated 1969-2013) does not contain *A Game of Thrones*, *A Clash of Kings*, *A Storm of Swords*, or *A Dance with Dragons* under any title variant or by George R.R. Martin as author — confirmed by direct search on both raw files. *A Feast for Crows* (book 4) is the only Song of Ice and Fire title present, so it stands in for the franchise; label it accurately (book 4 specifically), not as "the Game of Thrones series" broadly. Similarly, *Percy Jackson and the Lightning Thief* and *A Court of Thorns and Roses* were checked and don't appear at all (ACOTAR postdates this dataset's 2013 cutoff).

**Editions are merged, not cherry-picked.** Several of these titles' reviews are fragmented across many editions in the raw data (e.g. Lord of the Rings has 7 separate boxed-set listings). Rather than picking just the single highest-review edition, `filter_to_curated_editions()` + `collapse_to_canonical_titles()` merge every hand-verified *same-text* edition (different binding/print run — hardcover, paperback, large-print, audiobook) into one canonical `title_id`, while excluding editions that are a genuinely different product: companion guides, coloring/activity books, movie tie-ins, calendars, roleplaying sourcebooks, study guides, other-language translations, and bind-ups that combine multiple stories (e.g. "Alice's Adventures in Wonderland *and Through the Looking-Glass*" is two stories, not one). Confirmed none of the candidate editions were DVDs or other non-book media.

**Data-quality finding from this merge:** several "different editions" turned out to be duplicate listings of the *same* reviews under different ISBNs/`Id`s — e.g. the 7 Lord of the Rings boxed-set editions summed to ~13,000 raw rows, but only ~1,862 were distinct reviews (same `user_id` + `review_time` repeated across up to 7 listings). Alice's Adventures in Wonderland would have shown ~7,600 reviews instead of the real 713 without this check. `collapse_to_canonical_titles()` deduplicates on `(title_id, user_id, review_time)` after merging editions specifically to catch this.

## Team workflow

- Nobody commits directly to `main`.
- All work happens on feature branches, merged via reviewed pull requests.

### Task division

| Owner | Track | Branch(es) | Key library | Produces |
|---|---|---|---|---|
| _(assign)_ | Text processing + representation (stages 2-3) | `feature/text-processing` | spaCy, NLTK, scikit-learn | `review_text_clean`, `review_text_normalized`, `sentences.csv`, `tfidf_top_terms.csv` — **blocks every track below**, since they all consume cleaned text |
| _(assign)_ | Evaluation (stage 6) | `feature/evaluation` | scikit-learn | Precision/recall/F1 + confusion matrix vs star-rating labels; pairs with the sentiment track |
| _(assign)_ | NER | `feature/ner` | spaCy | `entity_text, entity_type` per review — characters, places, authors, series |
| _(assign)_ | Keyword extraction | `feature/keyword-extraction` | KeyBERT | Top `keyword, score, rank` per review |
| _(assign)_ | Aspect tagging + sentiment analysis | `feature/sentiment` | rule-based matching, then transformers | `sentence_text, aspect` then `sentiment_label, sentiment_score` per aspect — bundled together since sentiment is explicitly *per-aspect*, so it needs aspect-tagged sentences as input; splitting these across two people would just create a mid-task handoff |
| _(assign)_ | LLM report + Streamlit app | `feature/llm-report`, `feature/streamlit-app` | anthropic, streamlit | Synthesized staff-pick report per book (`src/llm_report.py`), then the demo UI over it (`app/streamlit_app.py`) — one person owns both since the report schema and the UI need to agree on shape anyway |

Note: "rule-based aspect tagging" is pipeline step 4 in the overview above but has no dedicated file — it lives inside `feature/sentiment`/`src/sentiment.py`, not a separate branch.

**Not yet assigned:** the three required deliverables (slide deck, demo video, and the working Streamlit link) aren't code tasks and don't fall to any track above by default — assign these explicitly rather than leaving them for a late scramble.

## Shared data schema (confirmed against EDA — see `notebooks/01_eda_raw_data.ipynb`)
![alt text](image.png)
Based on the actual raw files in `data/raw/`:

- `Books_rating.csv` (3,000,000 rows): `Id, Title, Price, User_id, profileName, review/helpfulness, review/score, review/time, review/summary, review/text`
- `books_data.csv` (212,404 rows): `Title, description, authors, image, previewLink, publisher, publishedDate, infoLink, categories, ratingsCount`

**Important:** `Id` in `Books_rating.csv` is a *book edition's* identifier (ISBN/ASIN), not a review ID, and **it is not unique per title**: the EDA found 221,998 distinct `Id`s against only 212,403 distinct `Title`s — different editions (hardcover/paperback/audiobook) of the same book get different `Id`s (e.g. "Atlas Shrugged" and "The Catcher in the Rye" each split across 3-4 `Id`s). `books_data.csv` has no `Id` column at all, only `Title`, so book-level metadata is joined by exact title match — which the EDA confirmed is clean (100% of the 212,403 titles in `Books_rating.csv` match exactly).

Because the goal is a staff-pick report *per book title* (not per edition), the pipeline aggregates on **title**, not on the raw `Id`, so that a title's reviews aren't undercounted just because they're spread across editions.

### Key convention

Every output table below carries `title_id` and `review_id` so all pipeline stages can be joined back together:

- `title_id` — generated from the normalised `Title` (e.g. lower-cased, whitespace-collapsed, then hashed or slugified) in `data_prep.py`. This is the canonical, edition-independent key used everywhere downstream.
- `book_id` — the raw `Id` value from `Books_rating.csv` (rename on load). Kept on `reviews_selected.csv` only, for traceability back to the source edition — not used as a join key downstream.
- `review_id` — not present in the raw data; generate one deterministically when loading (e.g. a hash of `User_id + Id + review/time`), after deduplication (see below), and reuse it everywhere downstream.

### Cleaning rules (`clean_reviews()`), validated in the EDA notebook

- **Exact duplicate rows**: 8,774 fully-duplicate rows exist in `Books_rating.csv` — drop them before generating `review_id`.
- **Same user reviewing the same edition more than once**: 71,758 rows share `(Id, User_id)` (e.g. an edited/resubmitted review). Default: keep the most recent by `review/time` and drop the rest — flag if the team wants both kept instead.
- **`review/helpfulness`**: split `"num/denom"` on `/`. 885,732 rows are `"0/0"` — treat as *no votes* (`helpfulness_ratio = NaN`), not a ratio of 0.
- **`publishedDate`**: formats are inconsistent (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`, garbage) — extract `published_year` (int, nullable) via regex rather than attempting full date parsing.
- **`authors` / `categories`** in `books_data.csv`: stored as stringified Python lists (e.g. `"['Fiction']"`) — parse with `ast.literal_eval`, not plain string splitting.

### `data/processed/reviews_selected.csv` (output of `data_prep.py`)

| column | source | notes |
|---|---|---|
| `title_id` | generated from `Title` | canonical key, shared across all editions of a title |
| `book_id` | `Id` | raw edition id, kept for traceability only |
| `review_id` | generated | stable id assigned once (post-dedup), reused downstream |
| `title` | `Title` | |
| `authors` | `books_data.csv: authors` | joined on title; parsed list |
| `categories` | `books_data.csv: categories` | joined on title; parsed list |
| `publisher` | `books_data.csv: publisher` | joined on title |
| `published_year` | `books_data.csv: publishedDate` | parsed year only, see cleaning rules |
| `user_id` | `User_id` | |
| `profile_name` | `profileName` | |
| `rating` | `review/score` | float, 1-5 |
| `helpfulness_num` / `helpfulness_denom` | `review/helpfulness` split on `/` | e.g. `"7/7"` → `7, 7`; `"0/0"` → no votes |
| `review_time` | `review/time` | convert unix timestamp → datetime |
| `review_summary` | `review/summary` | |
| `review_text` | `review/text` | raw text, preserved unchanged |
| `review_text_clean` | `text_processing.py` | stage 2: entities unescaped, contractions expanded, sentence boundaries repaired — for transformers/spaCy/KeyBERT/LLM |
| `review_text_normalized` | `text_processing.py` | stage 2: additionally lowercased, stopwords removed, lemmatized — for TF-IDF/BoW |
| `edition_title` | `Title` | the pre-merge per-edition title, kept by `collapse_to_canonical_titles()` |

### `data/processed/book_stats.csv` (title-selection working table)

| column | notes |
|---|---|
| `title_id` | |
| `title` | |
| `review_count` | reviews per title, summed across all editions |
| `rating_mean` | |
| `rating_std` | polarisation signal used for title selection |

### `data/processed/sentences.csv` (output of `text_processing.py`, stage 2)

One row per sentence — the input the rule-based aspect tagger consumes. 71,446 sentences from 9,035 reviews (mean 7.9 per review).

| column | notes |
|---|---|
| `title_id` | |
| `review_id` | |
| `sentence_id` | 0-based position within its review; `(review_id, sentence_id)` is unique |
| `sentence_text` | split from `review_text_clean`, never from raw `review_text` |

### `data/processed/tfidf_top_terms.csv` (output of `representation.py`, stage 3)

| column | notes |
|---|---|
| `title_id` / `title` | one document per book, six documents total |
| `term` | unigram or bigram |
| `score` | TF-IDF weight |
| `rank` | 1 = highest-weighted term for that book |

Deliberately the same shape as the keywords table below, so the TF-IDF baseline and KeyBERT's embedding-based keywords can be joined and compared directly — the lecture's Bag-of-Words → Word Embeddings contrast, on this project's own data.

### Pipeline stage outputs (must all key on `title_id` + `review_id`)

- **`ner.py` → entities**: `title_id, review_id, entity_text, entity_type, start_char, end_char`
- **`keyword_extraction.py` → keywords**: `title_id, review_id, keyword, score, rank`
- **Rule-based aspect tagging → aspects**: `title_id, review_id, sentence_text, aspect` — agree a fixed aspect vocabulary up front, e.g. `plot, characters, writing_style, pacing, value_price, physical_quality, other`
- **`sentiment.py` → sentiment**: `title_id, review_id, aspect, sentiment_label (positive/negative/neutral), sentiment_score` — use `aspect = "overall"` for whole-review sentiment so the same table covers both cases
- **`llm_report.py` input**: aggregates the above per `title_id` (top keywords, dominant entities, sentiment by aspect) into the context passed to the LLM
- **`evaluation.py` (stage 6)**: reads the `aspect == "overall"` rows of the sentiment table and scores them against labels derived from the star `rating` (4-5 → positive, 3 → neutral, 1-2 → negative). Reports per-class precision/recall/F1, a confusion matrix, and the majority-class baseline

**On reading the evaluation numbers:** the gold distribution is 82.2% positive / 10.1% negative / 7.7% neutral, so a model that predicts "positive" unconditionally already scores **0.822 accuracy** — at **macro-F1 0.301**. Quote macro-F1, not accuracy. Note too that the star rating is a proxy: a 5-star review can contain negative sentences, so disagreement is not purely model error.

This is confirmed against the raw data via EDA, but still a proposal for team sign-off on: the dedup defaults above, the aspect vocabulary, and the sentiment scale (e.g. -1..1 vs 0..1) — agree these together before writing pipeline code against them.
