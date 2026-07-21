"""
llm_report.py
=============
Stage 5 capstone: the LLM-written staff-pick report per book.

This is the product the whole pipeline feeds. It takes the structured
outputs of the earlier stages -- aspect-level sentiment (sentiment.py),
keywords (keyword_extraction.py) and named entities (ner.py) -- and asks
an LLM to synthesise them into a short, plain-language recommendation an
indie bookshop could actually put on a shelf card.

Design choice: the LLM never sees raw reviews
----------------------------------------------
The model is given only the *aggregated* signals -- net sentiment per
aspect, the top keywords, the most-mentioned characters/places -- not
the review text itself. Three reasons:

- it keeps the prompt small and cheap (one call per book, six books);
- it grounds the report in the pipeline's own findings, so the write-up
  reflects the analysis rather than the LLM's own prior knowledge of the
  book;
- it makes the LLM's job synthesis, not analysis, which is what it is
  reliable at. The brief's own guidance: the LLM should *complement* the
  NLP pipeline, not replace it.

This means the report is only as good as the stages upstream, which is
the point -- it is a presentation layer over real analysis, and every
claim in it traces back to a number in data/processed/.

Provider
--------
Uses OpenAI (the key in .env as OPENAI_API_KEY, loaded via python-dotenv).
The brief names OpenAI as an acceptable platform. MODEL defaults to
gpt-4o-mini: cheap, fast, and more than capable for a six-paragraph
synthesis task.

Usage
-----
    python src/llm_report.py                 # all six books
    python src/llm_report.py --limit 1       # just the first, to preview
    python src/llm_report.py --dry-run       # build prompts, no API calls

Requires OPENAI_API_KEY in .env (see .env.example).
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

MODEL = "gpt-4o-mini"
PROCESSED_DIR = Path("data/processed")

# The six aspects the sentiment stage tags, in the order a reader cares
# about them. "other" and "overall" are handled separately.
ASPECTS = ["plot", "characters", "writing_style", "pacing", "value_price", "physical_quality"]

# Minimum tagged sentences for an aspect's sentiment to be worth reporting.
# Below this the net-sentiment number is too noisy to trust (e.g. pacing on
# the smaller titles can rest on a handful of sentences).
MIN_ASPECT_SUPPORT = 15


def _net_sentiment(labels: pd.Series) -> int:
    """Net sentiment as a percentage: %positive - %negative, rounded to an int."""
    if labels.empty:
        return 0
    return round(100 * ((labels == "positive").mean() - (labels == "negative").mean()))


def build_book_context(title_id: str, sentiment: pd.DataFrame, keywords: pd.DataFrame,
                       entities: pd.DataFrame, stats: pd.DataFrame) -> dict:
    """
    Assemble the structured, per-book evidence the LLM will synthesise.

    Everything here is a number or a short label derived from the pipeline
    outputs -- no raw review text. Returned as a plain dict so it can be
    inspected (or dumped with --dry-run) before any API call is made.
    """
    row = stats.loc[stats.title_id == title_id].iloc[0]

    book_sent = sentiment[sentiment.title_id == title_id]
    overall = book_sent[book_sent.aspect == "overall"]

    aspect_sentiment = {}
    for aspect in ASPECTS:
        labels = book_sent.loc[book_sent.aspect == aspect, "sentiment_label"]
        if len(labels) >= MIN_ASPECT_SUPPORT:
            aspect_sentiment[aspect] = {"net": _net_sentiment(labels), "mentions": int(len(labels))}

    top_keywords = (
        keywords[keywords.title_id == title_id].sort_values("rank")["term"].head(8).tolist()
    )
    top_entities = [
        f"{r.entity_text} ({r.entity_type})"
        for r in entities[entities.title_id == title_id]
        .sort_values("mention_count", ascending=False)
        .head(8)
        .itertuples()
    ]

    return {
        "title": row.title,
        "review_count": int(row.review_count),
        "rating_mean": round(float(row.rating_mean), 2),
        "overall_net_sentiment": _net_sentiment(overall["sentiment_label"]),
        "sentiment_by_aspect": aspect_sentiment,
        "top_keywords": top_keywords,
        "top_entities": top_entities,
    }


def _prompt(context: dict) -> list[dict]:
    """Build the chat messages for one book from its structured context."""
    system = (
        "You are a book buyer writing a short internal 'staff pick' brief for an "
        "independent bookshop deciding whether to feature a title. You are given "
        "structured findings from an analysis of real reader reviews -- NOT the reviews "
        "themselves. Base every statement on the numbers provided. Do not invent plot "
        "details or quotes. Net sentiment runs from -100 (all negative) to +100 (all "
        "positive). Be concrete and honest: if an aspect is weak, say so -- a buyer needs "
        "the real picture, not marketing copy."
    )
    user = (
        "Write a staff-pick brief of about 120-160 words for this title. Structure it as:\n"
        "1. A one-line verdict (feature it prominently / feature with a caveat / shelve but "
        "don't push).\n"
        "2. What readers love most (cite the strongest aspects and themes).\n"
        "3. The main reservation, if any (cite the weakest aspect).\n"
        "4. Who to hand-sell it to.\n\n"
        "Structured findings (JSON):\n"
        + json.dumps(context, indent=2, ensure_ascii=False)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_report(context: dict, client, model: str = MODEL) -> str:
    """Generate the staff-pick brief for a single book from its context dict."""
    response = client.chat.completions.create(
        model=model,
        messages=_prompt(context),
        temperature=0.4,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


def load_inputs() -> tuple[pd.DataFrame, ...]:
    """Load the four aggregated pipeline outputs the report is built from."""
    return (
        pd.read_csv(PROCESSED_DIR / "sentiment_scores.csv"),
        pd.read_csv(PROCESSED_DIR / "keywords_by_book.csv"),
        pd.read_csv(PROCESSED_DIR / "entities_top_by_title.csv"),
        pd.read_csv(PROCESSED_DIR / "book_stats.csv"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate LLM staff-pick reports per book")
    parser.add_argument("--limit", type=int, help="Only the first N books (preview)")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts and context, make no API calls")
    parser.add_argument("--model", default=MODEL, help=f"OpenAI model (default {MODEL})")
    args = parser.parse_args()

    sentiment, keywords, entities, stats = load_inputs()
    title_ids = stats.sort_values("review_count", ascending=False)["title_id"].tolist()
    if args.limit:
        title_ids = title_ids[: args.limit]

    load_dotenv()
    client = None
    if not args.dry_run:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY not found. Copy .env.example to .env and add your key.")
        from openai import OpenAI

        client = OpenAI()

    rows = []
    for title_id in title_ids:
        context = build_book_context(title_id, sentiment, keywords, entities, stats)
        print(f"\n{'=' * 70}\n{context['title']}  "
              f"({context['review_count']:,} reviews, {context['rating_mean']}/5)\n{'=' * 70}")

        if args.dry_run:
            print(json.dumps(context, indent=2, ensure_ascii=False))
            continue

        report = generate_report(context, client, args.model)
        print(report)
        rows.append({"title_id": title_id, "title": context["title"], "report": report})

    if rows:
        out = PROCESSED_DIR / "staff_pick_reports.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nWrote {len(rows)} reports to {out}")
