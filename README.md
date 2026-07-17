# Book Reviews Intelligence: Helping Indie Bookshops Choose What to Shelf

An NLP pipeline that turns Amazon book reviews into quick, usable insight reports (e.g. staff-pick style summaries) to help small independent bookshops decide which titles to feature — demoed via a Streamlit prototype.

## Business framing

Independent bookshops have limited shelf space and no in-house data or analytics team, unlike large publishers or retailers who can run their own market research. This tool gives an indie bookshop a fast, evidence-based read on what readers actually think about a title — what they love, what they don't, and why — before committing scarce shelf space to it.

**Note on the data source:** Amazon reviews are used purely as a proxy for general reader sentiment, not because the bookshop use case involves Amazon as a retailer. The dataset is simply a large, accessible source of real reader opinions on specific titles; the same pipeline could in principle run on reviews from any source.

## Pipeline overview

1. **Data prep + title selection** (`src/data_prep.py`) — load and clean raw reviews, then select 3-5 titles with high review volume *and* polarised (mixed) ratings, since these give the richest material for an insight report.
2. **NER** (`src/ner.py`) — extract named entities (characters, places, authors, series, etc.) from review text.
3. **Keyword extraction** (`src/keyword_extraction.py`) — surface the key terms/phrases readers use when discussing a book.
4. **Rule-based aspect tagging (classification)** — tag review text/sentences by aspect (e.g. plot, pacing, characters, writing style).
5. **Sentiment analysis per aspect** (`src/sentiment.py`) — score sentiment for each tagged aspect, not just overall.
6. **LLM-generated summary/staff-pick report** (`src/llm_report.py`) — synthesise the above into a short, staff-pick style report per book.
7. **Streamlit prototype** (`app/streamlit_app.py`) — browse the generated reports.

## Folder structure

```
data/
  raw/          # Downloaded Kaggle dataset — gitignored, never committed
  processed/    # Cleaned + filtered data (3-5 titles) — small, tracked in git
notebooks/      # Exploration only — not final pipeline code
src/
  data_prep.py          # Download guidance, cleaning, title selection
  ner.py                # Named entity recognition
  keyword_extraction.py # Keyword/keyphrase extraction
  sentiment.py          # Sentiment analysis (overall + per aspect)
  llm_report.py         # LLM-generated staff-pick report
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
python src/data_prep.py
```

This cleans the data, selects 3-5 titles (high review volume + polarised ratings), and saves the filtered result to `data/processed/`.

## Scope

This is a deliberately scoped prototype covering **3-5 book titles**, by design — per the assignment brief's preference for a well-executed simple pipeline over an overextended, complex one. The goal is a clean, working end-to-end pipeline on a small, well-chosen sample, not full-dataset coverage.

## Team workflow

- Nobody commits directly to `main`.
- All work happens on feature branches, merged via reviewed pull requests:
  - `feature/ner`
  - `feature/sentiment`
  - `feature/keyword-extraction`
  - `feature/llm-report`
  - `feature/streamlit-app`

## Shared data schema (confirmed against EDA — see `notebooks/01_eda_raw_data.ipynb`)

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
| `review_text` | `review/text` | |

### `data/processed/book_stats.csv` (title-selection working table)

| column | notes |
|---|---|
| `title_id` | |
| `title` | |
| `review_count` | reviews per title, summed across all editions |
| `rating_mean` | |
| `rating_std` | polarisation signal used for title selection |

### Pipeline stage outputs (must all key on `title_id` + `review_id`)

- **`ner.py` → entities**: `title_id, review_id, entity_text, entity_type, start_char, end_char`
- **`keyword_extraction.py` → keywords**: `title_id, review_id, keyword, score, rank`
- **Rule-based aspect tagging → aspects**: `title_id, review_id, sentence_text, aspect` — agree a fixed aspect vocabulary up front, e.g. `plot, characters, writing_style, pacing, value_price, physical_quality, other`
- **`sentiment.py` → sentiment**: `title_id, review_id, aspect, sentiment_label (positive/negative/neutral), sentiment_score` — use `aspect = "overall"` for whole-review sentiment so the same table covers both cases
- **`llm_report.py` input**: aggregates the above per `title_id` (top keywords, dominant entities, sentiment by aspect) into the context passed to the LLM

This is confirmed against the raw data via EDA, but still a proposal for team sign-off on: the dedup defaults above, the aspect vocabulary, and the sentiment scale (e.g. -1..1 vs 0..1) — agree these together before writing pipeline code against them.
