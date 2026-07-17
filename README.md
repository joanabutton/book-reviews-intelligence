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

## Shared data schema (proposed — confirm with the team before building on it)

Based on the actual raw files in `data/raw/`:

- `Books_rating.csv`: `Id, Title, Price, User_id, profileName, review/helpfulness, review/score, review/time, review/summary, review/text`
- `books_data.csv`: `Title, description, authors, image, previewLink, publisher, publishedDate, infoLink, categories, ratingsCount`

**Important:** `Id` in `Books_rating.csv` is the *book's* identifier (ISBN/ASIN), not a review ID — it repeats across every review of the same title. `books_data.csv` has no `Id` column at all, only `Title`, so book-level metadata can only be joined by exact title match. That's acceptable once we're down to 3-5 selected titles, but is a known weak point (different editions can share a title).

### Key convention

Every output table below carries `book_id` and `review_id` so all four pipeline stages can be joined back together:

- `book_id` — the `Id` value from `Books_rating.csv` (rename on load). Stable, unique per title.
- `review_id` — not present in the raw data; generate one deterministically when loading (e.g. row index, or a hash of `User_id + Id + review/time`) in `data_prep.py`, and reuse it everywhere downstream.

### `data/processed/reviews_selected.csv` (output of `data_prep.py`)

| column | source | notes |
|---|---|---|
| `book_id` | `Id` | |
| `review_id` | generated | stable id assigned once, reused downstream |
| `title` | `Title` | |
| `authors` | `books_data.csv: authors` | joined on title |
| `categories` | `books_data.csv: categories` | joined on title |
| `publisher` | `books_data.csv: publisher` | joined on title |
| `published_date` | `books_data.csv: publishedDate` | |
| `user_id` | `User_id` | |
| `profile_name` | `profileName` | |
| `rating` | `review/score` | float, 1-5 |
| `helpfulness_num` / `helpfulness_denom` | `review/helpfulness` split on `/` | e.g. `"7/7"` → `7, 7` |
| `review_time` | `review/time` | convert unix timestamp → datetime |
| `review_summary` | `review/summary` | |
| `review_text` | `review/text` | |

### `data/processed/book_stats.csv` (title-selection working table)

| column | notes |
|---|---|
| `book_id` | |
| `title` | |
| `review_count` | reviews per book |
| `rating_mean` | |
| `rating_std` | polarisation signal used for title selection |

### Pipeline stage outputs (must all key on `book_id` + `review_id`)

- **`ner.py` → entities**: `book_id, review_id, entity_text, entity_type, start_char, end_char`
- **`keyword_extraction.py` → keywords**: `book_id, review_id, keyword, score, rank`
- **Rule-based aspect tagging → aspects**: `book_id, review_id, sentence_text, aspect` — agree a fixed aspect vocabulary up front, e.g. `plot, characters, writing_style, pacing, value_price, physical_quality, other`
- **`sentiment.py` → sentiment**: `book_id, review_id, aspect, sentiment_label (positive/negative/neutral), sentiment_score` — use `aspect = "overall"` for whole-review sentiment so the same table covers both cases
- **`llm_report.py` input**: aggregates the above per `book_id` (top keywords, dominant entities, sentiment by aspect) into the context passed to the LLM

This is a starting proposal, not a final decision — the team should confirm the aspect vocabulary and sentiment scale (e.g. -1..1 vs 0..1) together before writing pipeline code against it.
