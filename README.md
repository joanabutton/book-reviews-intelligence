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

## Shared data schema (placeholder)

The exact column structure for aspect/sentiment/entity outputs (e.g. column names, ID conventions, how per-aspect sentiment is represented) **must be agreed by the team before pipeline code is finalised**, so that all four people's outputs are compatible with each other and with the final report/Streamlit stages. This section should be filled in with the agreed schema once discussed.
