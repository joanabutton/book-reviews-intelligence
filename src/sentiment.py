"""
sentiment.py
============
Sentiment analysis per review, and per aspect once aspects have been
tagged (e.g. plot, pacing, characters, writing style).
Owner: feature/sentiment

Stage 5 (NLP Tasks) of the taught workflow, using the Stage 4 (Neural
NLP) transformer model named in MODEL_NAME.

Consumes Stage 2 output
-----------------------
Sentences come from `data/processed/sentences.csv`, produced by
`text_processing.py`. This module used to split sentences itself with
NLTK over the raw `review_text`, but raw text carries a scraped-data
defect -- 34.5% of reviews are missing the space at a sentence boundary
("...spotlight.Loved it!") -- which made 13.6% of the resulting
"sentences" two merged sentences carrying two different aspects. Stage 2
repairs those boundaries before splitting, so consuming its output
removes the defect and avoids splitting the same text twice.
"""

import re
import time

import pandas as pd
from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# The model accepts 512 *tokens* (roughly 2,000 characters). Truncation is
# delegated to the tokenizer via truncation=True rather than slicing the
# string: an earlier version cut text at 512 *characters*, which discarded
# a median 485 characters from the 55% of reviews longer than that, and
# cost the model roughly half its recall on positive reviews.
MAX_TOKENS = 512

# Sentences per forward pass. Scoring ~71k sentences one row at a time via
# DataFrame.iterrows() takes hours on CPU; batching brings it to minutes.
BATCH_SIZE = 32

# How often to report progress, in texts. Small enough to give an early
# throughput estimate on a multi-hour run, large enough not to spam the log.
CHUNK_SIZE = 2000

# Fixed aspect vocabulary from the project README. Tune these keyword lists
# against real data — this is a reasonable first pass, not final.
ASPECT_LEXICON = {
    "plot": ["plot", "story", "storyline", "twist", "ending", "climax", "narrative"],
    "characters": ["character", "protagonist", "villain", "cast", "hero", "heroine"],
    "writing_style": ["writing", "prose", "style", "voice", "dialogue", "language"],
    "pacing": ["pacing", "paced", "slow", "dragged", "rushed", "fast-paced"],
    "value_price": ["price", "expensive", "cheap", "worth", "value", "cost", "money"],
    "physical_quality": [
        "paperback", "hardcover", "binding", "print", "pages", "cover",
        "fell apart", "quality",
    ],
}

_sentiment_pipe = None  # lazy-loaded so importing this module doesn't force a model download


def _get_pipe():
    global _sentiment_pipe
    if _sentiment_pipe is None:
        _sentiment_pipe = pipeline("sentiment-analysis", model=MODEL_NAME, tokenizer=MODEL_NAME)
    return _sentiment_pipe


def _score_texts(texts: list[str], label: str = "scoring") -> list[dict]:
    """
    Score a list of texts in batches, letting the tokenizer truncate.

    Shared by both scoring functions so the truncation and batching rules
    are defined once.

    Reports progress every CHUNK_SIZE texts with flush=True. This matters:
    a full run takes hours, and Python buffers stdout when the output is
    piped or redirected -- so without an explicit flush the job looks
    identical to a hung process for its entire duration. The first run of
    this module was a black box for three hours for exactly that reason.
    """
    pipe = _get_pipe()
    texts = [str(t) for t in texts]
    total = len(texts)
    started = time.time()
    results: list[dict] = []

    for start in range(0, total, CHUNK_SIZE):
        chunk = texts[start : start + CHUNK_SIZE]
        results.extend(
            pipe(chunk, truncation=True, max_length=MAX_TOKENS, batch_size=BATCH_SIZE)
        )

        done = len(results)
        elapsed = time.time() - started
        rate = done / elapsed if elapsed else 0
        remaining = (total - done) / rate if rate else 0
        print(
            f"    {label}: {done:,}/{total:,} ({done / total:.0%}) "
            f"| {rate:.0f}/s | ~{remaining / 60:.0f} min left",
            flush=True,
        )

    return results


def _tag_sentence_aspects(sentence: str) -> list[str]:
    """Return every aspect whose keyword appears in the sentence, or ['other'] if none match."""
    text = sentence.lower()
    hits = [
        aspect for aspect, keywords in ASPECT_LEXICON.items()
        if any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)
    ]
    return hits if hits else ["other"]


def build_sentence_aspects(sentences: pd.DataFrame) -> pd.DataFrame:
    """Rule-based aspect tagging (pipeline step 4).

    Input: the Stage 2 sentence table (`data/processed/sentences.csv`) with
    title_id, review_id, sentence_id, sentence_text.
    Output: DataFrame with title_id, review_id, sentence_text, aspect — this is the
    'reviews_with_aspects' table that score_sentiment_by_aspect expects.

    One row per sentence *per aspect it matched*: a sentence mentioning two
    things ("the pacing killed an otherwise great plot") appears twice, once
    per aspect. That is intended, not duplication."""
    rows = []
    for _, row in sentences.iterrows():
        sentence = str(row["sentence_text"]).strip()
        if not sentence:
            continue
        for aspect in _tag_sentence_aspects(sentence):
            rows.append({
                "title_id": row["title_id"],
                "review_id": row["review_id"],
                "sentence_text": sentence,
                "aspect": aspect,
            })
    return pd.DataFrame(rows)


def score_sentiment(reviews: pd.DataFrame, text_col: str = "review_text_clean") -> pd.DataFrame:
    """Compute sentiment scores for a DataFrame of review texts (one overall pass per review).
    Input: DataFrame with title_id, review_id, and `text_col`.
    Output: DataFrame with title_id, review_id, aspect ('overall'), sentiment_label, sentiment_score.

    Defaults to the Stage 2 `review_text_clean` column rather than raw
    `review_text`: entities are unescaped and contractions expanded, but
    casing and punctuation are preserved, which is what a transformer wants."""
    if text_col not in reviews.columns:
        text_col = "review_text"

    results = _score_texts(reviews[text_col].tolist(), "whole reviews")
    return pd.DataFrame({
        "title_id": reviews["title_id"].values,
        "review_id": reviews["review_id"].values,
        "aspect": "overall",
        "sentiment_label": [r["label"] for r in results],
        "sentiment_score": [round(float(r["score"]), 4) for r in results],
    })


def score_sentiment_by_aspect(reviews_with_aspects: pd.DataFrame) -> pd.DataFrame:
    """Compute sentiment scores broken down by tagged aspect.
    Input: output of build_sentence_aspects() — title_id, review_id, sentence_text, aspect.
    Output: DataFrame with title_id, review_id, aspect, sentiment_label, sentiment_score."""
    results = _score_texts(reviews_with_aspects["sentence_text"].tolist(), "aspect sentences")
    return pd.DataFrame({
        "title_id": reviews_with_aspects["title_id"].values,
        "review_id": reviews_with_aspects["review_id"].values,
        "aspect": reviews_with_aspects["aspect"].values,
        "sentiment_label": [r["label"] for r in results],
        "sentiment_score": [round(float(r["score"]), 4) for r in results],
    })


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Aspect tagging + sentiment pipeline")
    parser.add_argument(
        "--input",
        default="data/processed/reviews_selected.csv",
        help="CSV with title_id, review_id, review_text_clean",
    )
    parser.add_argument(
        "--sentences",
        default="data/processed/sentences.csv",
        help="Stage 2 sentence table with title_id, review_id, sentence_text",
    )
    parser.add_argument("--output-dir", default="data/processed", help="Where to write the output CSVs")
    parser.add_argument("--limit", type=int, help="Score only the first N reviews (for a quick smoke test)")
    args = parser.parse_args()

    reviews_df = pd.read_csv(args.input)
    sentences_df = pd.read_csv(args.sentences)

    if args.limit:
        reviews_df = reviews_df.head(args.limit)
        sentences_df = sentences_df[sentences_df["review_id"].isin(set(reviews_df["review_id"]))]

    print(f"Stage 5 -- aspect tagging over {len(sentences_df):,} sentences from {len(reviews_df):,} reviews")
    reviews_with_aspects = build_sentence_aspects(sentences_df)
    print(f"  tagged {len(reviews_with_aspects):,} sentence-aspect pairs; scoring...")

    aspect_sentiment_df = score_sentiment_by_aspect(reviews_with_aspects)
    print(f"  scored aspects; scoring {len(reviews_df):,} whole reviews...")
    overall_sentiment_df = score_sentiment(reviews_df)

    sentiment_scores_df = pd.concat([aspect_sentiment_df, overall_sentiment_df], ignore_index=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reviews_with_aspects.to_csv(output_dir / "sentence_aspects.csv", index=False)
    sentiment_scores_df.to_csv(output_dir / "sentiment_scores.csv", index=False)

    print(f"Wrote {len(reviews_with_aspects):,} tagged sentences and "
          f"{len(sentiment_scores_df):,} sentiment rows to {output_dir}/")