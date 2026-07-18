# Aspect Tagging + Sentiment (`feature/sentiment`)

## What this does

`src/sentiment.py` implements the aspect tagging + sentiment track of the NLP pipeline:

1. **Rule-based aspect tagging** — splits each review into sentences and tags every sentence against a fixed aspect vocabulary (`plot`, `characters`, `writing_style`, `pacing`, `value_price`, `physical_quality`, `other`) using a keyword lexicon.
2. **Transformer sentiment scoring** — runs `cardiffnlp/twitter-roberta-base-sentiment-latest` over every aspect-tagged sentence, plus one extra "overall" pass per full review.

## What I did

Ran the pipeline against `data/processed/reviews_selected.csv`, producing two output files in `data/processed/`:

- `sentence_aspects.csv` — every review sentence tagged with the aspect(s) it discusses
- `sentiment_scores.csv` — sentiment (positive/neutral/negative + confidence) for every tagged sentence, plus one overall sentiment score per full review

This confirms the pipeline runs end-to-end on real project data, not just placeholder rows.

## How to run it

```bash
python src/sentiment.py --input data/processed/reviews_selected.csv --output-dir data/processed
```

First run downloads the sentiment model (~500MB) once; it caches locally after that. Runtime after that scales with the number of sentences in the input file.

## Output schemas

### `sentence_aspects.csv`

| title_id | review_id | sentence_text | aspect |
|---|---|---|---|

One row per sentence **per aspect it matched**. A sentence mentioning two things (e.g. "the pacing killed an otherwise great plot") appears twice — once tagged `pacing`, once tagged `plot`. This is expected, not a duplicate.

### `sentiment_scores.csv`

| title_id | review_id | aspect | sentiment_label | sentiment_score |
|---|---|---|---|---|

- **`aspect`** — which aspect this score is about, or `overall` for the whole-review pass.
- **`sentiment_label`** — `positive`, `neutral`, or `negative`.
- **`sentiment_score`** — model confidence in that label, 0–1. A `positive` row at `0.95` means high confidence; `0.55` is a close call between classes and worth spot-checking rather than trusting blindly.

## How to sanity-check the results in Excel

1. Filter `sentiment_scores.csv` to `aspect = pacing` (or any other aspect), sort by `sentiment_score` descending.
2. Skim the top rows — do the most confidently-negative "pacing" rows correspond to reviews actually complaining about slow pacing? If yes, the pipeline is behaving as intended.
3. For a per-title view: pivot table with `aspect` in rows, `sentiment_label` in columns, count of rows as values, filtered/grouped by `title_id`. This shows at a glance which aspects get complained about most per book — useful for the interpretation writeup.

## Known limitations

- The aspect lexicon is a first pass, not tuned against the full dataset yet.
- The sentiment model can miss sarcasm or mixed-sentiment sentences (e.g. "great plot, terrible ending").
