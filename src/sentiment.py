"""
sentiment.py
============
Sentiment analysis per review, and per aspect once aspects have been
tagged (e.g. plot, pacing, characters, writing style).
Owner: feature/sentiment
"""

import re

import nltk
import pandas as pd
from nltk.tokenize import sent_tokenize
from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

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


def _ensure_nltk_data():
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def _tag_sentence_aspects(sentence: str) -> list[str]:
    """Return every aspect whose keyword appears in the sentence, or ['other'] if none match."""
    text = sentence.lower()
    hits = [
        aspect for aspect, keywords in ASPECT_LEXICON.items()
        if any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)
    ]
    return hits if hits else ["other"]


def build_sentence_aspects(reviews: pd.DataFrame) -> pd.DataFrame:
    """Rule-based aspect tagging (pipeline step 4).
    Input: DataFrame with title_id, review_id, review_text.
    Output: DataFrame with title_id, review_id, sentence_text, aspect — this is the
    'reviews_with_aspects' table that score_sentiment_by_aspect expects."""
    _ensure_nltk_data()
    rows = []
    for _, row in reviews.iterrows():
        for sent in sent_tokenize(str(row["review_text"])):
            sent = sent.strip()
            if not sent:
                continue
            for aspect in _tag_sentence_aspects(sent):
                rows.append({
                    "title_id": row["title_id"],
                    "review_id": row["review_id"],
                    "sentence_text": sent,
                    "aspect": aspect,
                })
    return pd.DataFrame(rows)


def score_sentiment(reviews: pd.DataFrame) -> pd.DataFrame:
    """Compute sentiment scores for a DataFrame of review texts (one overall pass per review).
    Input: DataFrame with title_id, review_id, review_text.
    Output: DataFrame with title_id, review_id, aspect ('overall'), sentiment_label, sentiment_score."""
    pipe = _get_pipe()
    rows = []
    for _, row in reviews.iterrows():
        result = pipe(str(row["review_text"])[:512])[0]
        rows.append({
            "title_id": row["title_id"],
            "review_id": row["review_id"],
            "aspect": "overall",
            "sentiment_label": result["label"],
            "sentiment_score": round(float(result["score"]), 4),
        })
    return pd.DataFrame(rows)


def score_sentiment_by_aspect(reviews_with_aspects: pd.DataFrame) -> pd.DataFrame:
    """Compute sentiment scores broken down by tagged aspect.
    Input: output of build_sentence_aspects() — title_id, review_id, sentence_text, aspect.
    Output: DataFrame with title_id, review_id, aspect, sentiment_label, sentiment_score."""
    pipe = _get_pipe()
    rows = []
    for _, row in reviews_with_aspects.iterrows():
        result = pipe(str(row["sentence_text"])[:512])[0]
        rows.append({
            "title_id": row["title_id"],
            "review_id": row["review_id"],
            "aspect": row["aspect"],
            "sentiment_label": result["label"],
            "sentiment_score": round(float(result["score"]), 4),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Aspect tagging + sentiment pipeline")
    parser.add_argument("--input", required=True, help="CSV with title_id, review_id, review_text")
    parser.add_argument("--output-dir", default=".", help="Where to write the output CSVs")
    args = parser.parse_args()

    reviews_df = pd.read_csv(args.input)

    reviews_with_aspects = build_sentence_aspects(reviews_df)
    aspect_sentiment_df = score_sentiment_by_aspect(reviews_with_aspects)
    overall_sentiment_df = score_sentiment(reviews_df)

    sentiment_scores_df = pd.concat([aspect_sentiment_df, overall_sentiment_df], ignore_index=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reviews_with_aspects.to_csv(output_dir / "sentence_aspects.csv", index=False)
    sentiment_scores_df.to_csv(output_dir / "sentiment_scores.csv", index=False)

    print(f"Wrote {len(reviews_with_aspects)} tagged sentences and "
          f"{len(sentiment_scores_df)} sentiment rows to {output_dir}/")