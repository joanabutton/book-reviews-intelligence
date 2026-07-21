# Aspect Tagging + Sentiment (`feature/sentiment`)

## What this does

`src/sentiment.py` implements the aspect tagging + sentiment track of the NLP pipeline:

1. **Rule-based aspect tagging** — tags every sentence against a fixed aspect vocabulary (`plot`, `characters`, `writing_style`, `pacing`, `value_price`, `physical_quality`, `other`) using a keyword lexicon. Sentences come from `data/processed/sentences.csv` (Stage 2), not from re-splitting raw text.
2. **Transformer sentiment scoring** — runs `cardiffnlp/twitter-roberta-base-sentiment-latest` over every aspect-tagged sentence, plus one extra "overall" pass per full review.

This is Stage 5 (NLP Tasks) of the taught workflow, using the Stage 4 (Neural NLP) transformer model.

## Outputs

Both written to `data/processed/`:

- `sentence_aspects.csv` — every review sentence tagged with the aspect(s) it discusses
- `sentiment_scores.csv` — sentiment (positive/neutral/negative + confidence) for every tagged sentence, plus one overall sentiment score per full review

## How to run it

```bash
python src/sentiment.py                 # uses the default paths below
python src/sentiment.py --limit 200     # quick smoke test on 200 reviews
```

Defaults: `--input data/processed/reviews_selected.csv`, `--sentences data/processed/sentences.csv`, `--output-dir data/processed`.

First run downloads the sentiment model (~500 MB) once, then caches. After that, the full 6-title dataset takes roughly 1–1.5 hours on CPU.

**Run `python src/text_processing.py` first** if `sentences.csv` does not exist — this module consumes it rather than splitting sentences itself.

## Corrections made after the first run

The original run was executed against an older `reviews_selected.csv` that predated the curated-title work, so it scored the five *rejected* political-polemic titles rather than the six fantasy titles. Three code issues were also fixed (see PR #4):

| Issue | Effect | Fix |
|---|---|---|
| `text[:512]` truncated **characters**, not tokens | 55% of reviews were cut mid-way (median 485 chars lost); ~half of positive reviews misread as negative | `truncation=True, max_length=512` — let the tokenizer decide |
| Sentences re-split from raw `review_text` with NLTK | 13.6% of "sentences" were two merged sentences with two different aspects | Consume Stage 2's `sentences.csv`, where boundaries are already repaired |
| Scored one row at a time via `iterrows()` | Hours of runtime on the larger corrected dataset | Batched at 32 per forward pass |

The aspect lexicon itself was not changed.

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
