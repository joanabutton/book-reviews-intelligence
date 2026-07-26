"""
llm_report.py
=============
Stage 5 capstone: the LLM-written staff-pick report per book, plus a
separate, deterministic stocking-decision heuristic.

This is the product the whole pipeline feeds. It takes the structured
outputs of the earlier stages -- aspect-level sentiment (sentiment.py),
keywords (keyword_extraction.py) and named entities (ner.py) -- and asks
an LLM to synthesise the LITERARY findings into a short, plain-language
recommendation an indie bookshop could actually put on a shelf card.

Two decisions are deliberately NOT left to the LLM
----------------------------------------------------
1. Which aspect is strongest/weakest, and whether the weakest is
   actually negative or merely "least positive" -- computed in Python
   (build_book_context) and handed to the LLM as already-true sentences
   ("facts"), not as raw numbers it must compare itself. An LLM asked to
   both compare six numbers AND write flowing prose is more likely to
   misstate which aspect is worst than a five-line Python comparison is.
2. The stocking verdict (Feature prominently / Stock confidently / ...)
   -- calculate_stock_verdict() below is a plain, documented, deterministic
   function with no model in the loop at all. It is a decision HEURISTIC
   stated as such, not a claim of objective truth -- see its docstring.

Literary content only -- no edition, price, or delivery findings
---------------------------------------------------------------------
The sentiment pipeline (sentiment.py) tags six aspects, but this report
only ever surfaces four: CONTENT_ASPECTS (plot, characters, writing_style,
pacing). value_price and physical_quality are deliberately excluded
end to end -- not just hidden in the UI, never computed into `facts`,
never passed to the LLM, never part of the fallback brief. Two reasons,
both about what this report is FOR (helping a bookshop decide whether to
stock a title):

1. These reviews are aggregated across many different physical editions
   of the same book (hardcover, paperback, audiobook, large print --
   see collapse_to_canonical_titles() in data_prep.py) with no per-edition
   breakdown retained. A complaint like "this paperback fell apart" is
   evidence about one specific printing, not the book as a literary work,
   and the pipeline has no way to say which printing a bookshop would
   even be ordering.
2. Price is exactly as edition-confounded (a $40 hardcover and an $8
   paperback of the same book have unrelated "worth it" sentiment) --
   and moot regardless, since a bookshop sets its own retail price
   independent of whatever an Amazon reviewer paid.

Neither exclusion affects calculate_stock_verdict(): its
negative_content_aspect_count input was always restricted to
CONTENT_ASPECTS only, so removing edition/price from the brief's text
changes nothing about the verdict math below.

Provider and caching
------------------------
Uses OpenAI (the key in .env as OPENAI_API_KEY, loaded via python-dotenv).
generate_report() is only ever called from this module's __main__ (an
offline batch script) -- the Streamlit dashboard never calls OpenAI live;
it reads the pre-generated data/processed/staff_pick_reports.csv, which
Streamlit's own @st.cache_data on load_data() caches for the life of the
process, so the brief is not re-requested on every rerun. If the API
call fails (network issue, quota, key missing) or a title has no row in
that CSV yet, build_fallback_brief() below produces a fully deterministic
substitute from the same structured facts -- shorter and plainer, but
never a raw error or a blank section for the bookseller reading it.

Usage
-----
    python src/llm_report.py                 # all six books
    python src/llm_report.py --limit 1       # just the first, to preview
    python src/llm_report.py --dry-run       # build context, no API calls

Requires OPENAI_API_KEY in .env (see .env.example) for real generation;
--dry-run needs no key.
"""

import argparse
import ast
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

MODEL = "gpt-4o-mini"
PROCESSED_DIR = Path("data/processed")

# The only aspects this report ever surfaces -- see the module docstring
# for why value_price/physical_quality are excluded entirely, not merely
# hidden in the UI.
CONTENT_ASPECTS = ["plot", "characters", "writing_style", "pacing"]

# Minimum tagged sentences for an aspect's sentiment to be worth reporting.
# Below this the net-sentiment number is too noisy to trust (e.g. pacing on
# the smaller titles can rest on a handful of sentences) -- used both when
# building the LLM's input facts and when counting negative aspects for
# calculate_stock_verdict(), so the two agree with each other.
MIN_ASPECT_SUPPORT = 15

TARGET_WORDS = (120, 180)  # the brief's requested length, min/max

# The five verdicts calculate_stock_verdict() can return, in order from
# most to least confident -- the canonical order for displaying all five
# alongside whichever one was actually selected for a given book, so a
# reader can see where this title sits on the full scale, not just an
# isolated label.
VERDICT_ORDER = [
    "Feature prominently",
    "Stock confidently",
    "Stock selectively",
    "Monitor reader response",
    "Low stocking priority",
]

# Promoted from calculate_stock_verdict()'s own local scope (identical
# values, zero logic change) so any caller -- e.g. the dashboard's
# plain-language factor labels -- can reuse the exact same numbers rather
# than risking a second, silently-drifting copy of the same threshold.
LOW_VOLUME = 200
HIGH_DISAGREEMENT = 1.15


def _net_sentiment(labels: pd.Series) -> int:
    """Net sentiment as a percentage: %positive - %negative, rounded to an int."""
    if labels.empty:
        return 0
    return round(100 * ((labels == "positive").mean() - (labels == "negative").mean()))


def _parse_str_list(val) -> list[str]:
    """authors/categories in reviews_selected.csv are stringified Python lists."""
    if isinstance(val, list):
        return val
    if not isinstance(val, str):
        return []
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [val]


def derive_audience_signal(categories: list[str]) -> str:
    """
    A conservative, generic (not book-specific) audience read from the
    book's own catalogued category string -- the only audience-relevant
    field this pipeline actually has. Deliberately narrow: this returns a
    broad readership description, never an invented demographic claim
    ("perfect for busy professionals") the data cannot support.
    """
    text = " ".join(c.lower() for c in categories)
    if "juvenile" in text or "children" in text:
        return "young readers and family/read-aloud audiences"
    if "young adult" in text:
        return "young adult readers"
    if "fantasy" in text:
        return "fantasy genre readers"
    if "adventure" in text:
        return "adventure genre readers"
    return "general fiction readers"


def build_book_context(title_id: str, sentiment: pd.DataFrame, keywords: pd.DataFrame,
                       entities: pd.DataFrame, stats: pd.DataFrame,
                       book_meta: pd.DataFrame) -> dict:
    """
    Assemble the structured, per-book evidence the LLM will synthesise --
    and the pre-computed conclusions (strongest/weakest aspect, which are
    genuinely negative vs merely least-positive) so the LLM does not have
    to do that comparison itself. No raw review text is included, only
    aggregated pipeline output -- see the module docstring for why.

    Handles the empty case: if no content aspect has enough tagged
    sentences to clear MIN_ASPECT_SUPPORT, strongest_approval/
    weakest_aspect are None and the "facts" list falls back to
    overall-sentiment-only language, rather than crashing on an empty
    max()/min().
    """
    row = stats.loc[stats.title_id == title_id].iloc[0]
    meta_row = book_meta.loc[book_meta.title_id == title_id]
    categories = _parse_str_list(meta_row["categories"].iloc[0]) if len(meta_row) else []

    book_sent = sentiment[sentiment.title_id == title_id]
    overall = book_sent[book_sent.aspect == "overall"]
    overall_net = _net_sentiment(overall["sentiment_label"])

    def scored(aspect_list):
        out = {}
        for aspect in aspect_list:
            labels = book_sent.loc[book_sent.aspect == aspect, "sentiment_label"]
            if len(labels) >= MIN_ASPECT_SUPPORT:
                out[aspect] = _net_sentiment(labels)
        return out

    content_scores = scored(CONTENT_ASPECTS)

    strongest_approval = max(content_scores, key=content_scores.get) if content_scores else None
    weakest_aspect = min(content_scores, key=content_scores.get) if content_scores else None
    negative_content_aspects = [a for a, v in content_scores.items() if v < 0]
    positive_content_aspects = [a for a, v in content_scores.items() if v >= 0]

    audience_signal = derive_audience_signal(categories)

    # Pre-digested, already-correct English sentences -- the LLM's job is
    # to turn these into flowing prose, not to decide what is true. This
    # is what actually enforces the brief's rules (never call a positive
    # aspect a weakness; never name the wrong aspect as "the" weakness):
    # the comparison is already done here, not left to the model.
    facts = [
        f"Average rating {row.rating_mean:.2f} out of 5 across {int(row.review_count):,} reviews.",
        f"Overall reader sentiment (net positive minus negative, across whole-review sentiment): {overall_net:+d} on a -100..+100 scale.",
    ]
    if strongest_approval:
        facts.append(
            f"The most positively received aspect is {strongest_approval} "
            f"(net {content_scores[strongest_approval]:+d})."
        )
    if weakest_aspect:
        if content_scores[weakest_aspect] < 0:
            facts.append(
                f"The clearest recurring weakness is {weakest_aspect} "
                f"(net {content_scores[weakest_aspect]:+d} -- more negative than positive mentions)."
            )
        else:
            facts.append(
                f"Every tracked literary aspect is net-positive; the least strongly praised is "
                f"{weakest_aspect} (net {content_scores[weakest_aspect]:+d}, still positive overall)."
            )
    else:
        facts.append("Not enough tagged sentences for any single aspect to report one reliably; "
                      "rely on overall sentiment and rating only.")
    if negative_content_aspects:
        facts.append(f"Aspects with net-negative literary sentiment: {', '.join(negative_content_aspects)}.")
    else:
        facts.append("No tracked literary aspect (plot, characters, writing style, pacing) scores net-negative.")
    facts.append(f"Likely audience, from the book's catalogued category ({categories or 'uncategorised'}): {audience_signal}.")

    top_keywords = keywords[keywords.title_id == title_id].sort_values("rank")["term"].head(8).tolist()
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
        "rating_std": round(float(row.rating_std), 2),
        "overall_net_sentiment": overall_net,
        "content_aspect_sentiment": content_scores,
        "strongest_approval": strongest_approval,
        "weakest_aspect": weakest_aspect,
        "negative_content_aspects": negative_content_aspects,
        "positive_content_aspects": positive_content_aspects,
        "audience_signal": audience_signal,
        "facts": facts,
        "top_keywords": top_keywords,
        "top_entities": top_entities,
    }


def calculate_stock_verdict(rating_mean: float, review_count: int, overall_net_sentiment: int,
                            rating_std: float, negative_content_aspect_count: int) -> dict:
    """
    Deterministic stocking-decision heuristic -- explicitly a decision
    HEURISTIC for a shop with limited shelf space, not an objective
    judgement of literary merit. No model is involved; every input is a
    number already computed elsewhere in this pipeline, and the same five
    inputs always produce the same verdict.

    Factors, each documented:
    - rating_mean (1-5): the plainest signal, the star rating itself.
    - review_count: volume -- how much evidence backs the other numbers.
      A thin sample makes every other number less trustworthy regardless
      of how good it looks, so low volume caps the verdict.
    - overall_net_sentiment (-100..100): %positive - %negative across
      whole-review sentiment -- a second, independent signal from the
      review TEXT rather than just the star click, that can corroborate
      or contradict the rating.
    - rating_std: standard deviation of star ratings -- how much readers
      disagree with each other, not how positive or negative they are.
      High disagreement means the "typical" customer experience is less
      predictable, independent of the average being good or bad.
    - negative_content_aspect_count: how many tracked LITERARY aspects
      (plot, characters, writing style, pacing -- not edition/price)
      score net-negative with enough evidence to trust -- a recurring,
      specific complaint pattern rather than one-off grumbling.

    Thresholds are fixed constants, not tuned per book -- the same
    function call with the same five numbers for a title never seen
    before returns a verdict exactly the same way.

    Returns {"verdict": str, "reasons": [str, ...]}. `reasons` are plain
    sentences for the UI, not just a bare label -- a bookseller reading
    "Monitor reader response" should also see WHY without re-deriving it.
    """
    thin_evidence = review_count < LOW_VOLUME
    divisive = rating_std >= HIGH_DISAGREEMENT

    reasons = [
        f"Average rating {rating_mean:.2f}/5 across {review_count:,} reviews; "
        f"overall review-text sentiment {overall_net_sentiment:+d}.",
    ]
    if thin_evidence:
        reasons.append(
            f"Only {review_count:,} reviews -- a thinner sample than this heuristic's {LOW_VOLUME}-review "
            "confidence floor, so these numbers carry more uncertainty."
        )
    if divisive:
        reasons.append(
            f"Rating dispersion is high (σ={rating_std:.2f}) -- readers disagree with each other more "
            "than usual for this shelf, independent of whether the average is good."
        )
    if negative_content_aspect_count >= 2:
        reasons.append(
            f"{negative_content_aspect_count} tracked literary aspects score net-negative -- "
            "a recurring pattern, not an isolated complaint."
        )
    elif negative_content_aspect_count == 1:
        reasons.append("One tracked literary aspect scores net-negative.")
    else:
        reasons.append("No tracked literary aspect scores net-negative.")

    if divisive or thin_evidence:
        if rating_mean >= 4.2 and overall_net_sentiment >= 30 and not thin_evidence:
            verdict = "Stock selectively"
        else:
            verdict = "Monitor reader response"
    elif rating_mean >= 4.4 and overall_net_sentiment >= 50 and negative_content_aspect_count == 0:
        verdict = "Feature prominently"
    elif rating_mean >= 4.0 and overall_net_sentiment >= 20 and negative_content_aspect_count <= 1:
        verdict = "Stock confidently"
    elif rating_mean >= 3.5 and overall_net_sentiment >= 0:
        verdict = "Stock selectively"
    else:
        verdict = "Low stocking priority"

    return {"verdict": verdict, "reasons": reasons}


def verdict_factor_rows(rating_mean: float, review_count: int, overall_net_sentiment: int,
                         rating_std: float, negative_content_aspect_count: int) -> list[dict]:
    """
    Plain-language restatement of the same five numbers calculate_stock_verdict()
    already uses, for a "why this verdict?" factor table -- e.g. "Rating
    strength: Very strong" instead of making a bookseller re-read raw
    thresholds. Mirrors calculate_stock_verdict()'s own thresholds exactly
    (including the shared LOW_VOLUME/HIGH_DISAGREEMENT constants) so the
    labels shown here can never disagree with the verdict actually chosen --
    this is a display-only restatement, not a second decision path.
    """
    if rating_mean >= 4.4:
        rating_label = "Very strong"
    elif rating_mean >= 4.0:
        rating_label = "Strong"
    elif rating_mean >= 3.5:
        rating_label = "Moderate"
    else:
        rating_label = "Weak"

    if review_count < LOW_VOLUME:
        evidence_label = "Low"
    elif review_count < LOW_VOLUME * 5:
        evidence_label = "Moderate"
    else:
        evidence_label = "High"

    if overall_net_sentiment >= 50:
        sentiment_label = "Strongly positive"
    elif overall_net_sentiment >= 20:
        sentiment_label = "Positive"
    elif overall_net_sentiment >= 0:
        sentiment_label = "Mixed"
    else:
        sentiment_label = "Negative"

    disagreement_label = "High" if rating_std >= HIGH_DISAGREEMENT else (
        "Moderate" if rating_std >= 0.9 else "Low"
    )

    if negative_content_aspect_count == 0:
        reservations_label = "None"
    elif negative_content_aspect_count == 1:
        reservations_label = "One aspect"
    else:
        reservations_label = "Multiple aspects"

    return [
        {"factor": "Rating strength", "value": rating_label},
        {"factor": "Review evidence", "value": evidence_label},
        {"factor": "Overall sentiment", "value": sentiment_label},
        {"factor": "Reader disagreement", "value": disagreement_label},
        {"factor": "Recurring reservations", "value": reservations_label},
    ]


def build_fallback_brief(context: dict) -> str:
    """
    A fully deterministic, template-based brief from the same `facts`
    used to prompt the LLM -- no API call, so this always works. Used
    when generate_report()'s OpenAI call fails, and reusable by the
    dashboard directly for any title with no row in
    staff_pick_reports.csv yet. Shorter and plainer than the LLM's
    version, but every sentence is one of the pre-computed `facts`, so it
    can never contradict them.
    """
    lines = ["Why it may sell:", "  " + context["facts"][0], "  " + context["facts"][1]]
    if context["strongest_approval"]:
        lines.append("  " + context["facts"][2])

    lines.append("What may hold it back:")
    weakness_fact = next((f for f in context["facts"] if "weakness" in f or "least strongly praised" in f), None)
    if weakness_fact:
        lines.append("  " + weakness_fact)
    else:
        lines.append("  No recurring literary complaint found among reviews with enough evidence.")

    lines.append("Who to hand-sell it to:")
    lines.append(f"  Likely audience: {context['audience_signal']}.")

    return "\n".join(lines)


def _prompt(context: dict) -> list[dict]:
    """Build the chat messages for one book from its structured context."""
    system = (
        "You are a book buyer writing a short internal 'staff pick' brief for an "
        "independent bookshop deciding whether to feature a title. Use ONLY the FACTS "
        "list given below as ground truth -- do not use any outside knowledge of this book, "
        "and do not compute your own comparisons between aspects; the facts already state "
        "which aspect is strongest/weakest and whether the weakest is genuinely negative or "
        "merely the least-positive one. Follow that framing exactly -- never call a "
        "net-positive aspect a weakness, and never name a different aspect as the main "
        "weakness than the one the facts name. Discuss ONLY the book's literary content "
        "(plot, characters, writing style, pacing) -- never mention price, physical edition, "
        "printing quality, shipping, or seller service; the reviews span many different "
        "editions and prices, which have nothing to do with whether the writing is good, and "
        "a bookshop sets its own price regardless of what a reviewer paid on another platform. "
        "Do not invent an audience or commercial claim beyond the one given. Do not include a "
        "verdict, recommendation stamp, or stocking decision -- that is generated separately."
    )
    user = (
        f"Write a staff-pick brief of {TARGET_WORDS[0]}-{TARGET_WORDS[1]} words for this title, "
        "in exactly three labelled parts:\n"
        "Why it may sell: (cite the strongest literary aspects/themes and the overall sentiment)\n"
        "What may hold it back: (cite the weakest literary aspect using the exact framing given -- "
        "literary content only, no edition/price/delivery commentary)\n"
        "Who to hand-sell it to: (use only the given audience signal)\n\n"
        "FACTS:\n" + "\n".join(f"- {f}" for f in context["facts"]) + "\n\n"
        "Supporting context (top keywords and entities readers mention):\n"
        f"Keywords: {', '.join(context['top_keywords'])}\n"
        f"Entities: {', '.join(context['top_entities'])}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_report(context: dict, client, model: str = MODEL) -> str:
    """
    Generate the staff-pick brief for a single book from its context dict.

    Falls back to build_fallback_brief() -- deterministically, from the
    same facts -- if the OpenAI call raises for any reason (network,
    quota, invalid key), rather than crashing the whole batch run over
    one title.
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=_prompt(context),
            temperature=0.4,
            max_tokens=400,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        print(f"  WARNING: OpenAI call failed ({exc!r}); using deterministic fallback brief.")
        return build_fallback_brief(context)


def load_inputs() -> tuple[pd.DataFrame, ...]:
    """Load the aggregated pipeline outputs the report is built from."""
    book_meta = pd.read_csv(
        PROCESSED_DIR / "reviews_selected.csv", usecols=["title_id", "categories"]
    ).drop_duplicates("title_id")
    return (
        pd.read_csv(PROCESSED_DIR / "sentiment_scores.csv"),
        pd.read_csv(PROCESSED_DIR / "keywords_by_book.csv"),
        pd.read_csv(PROCESSED_DIR / "entities_top_by_title.csv"),
        pd.read_csv(PROCESSED_DIR / "book_stats.csv"),
        book_meta,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate LLM staff-pick reports per book")
    parser.add_argument("--limit", type=int, help="Only the first N books (preview)")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts and context, make no API calls")
    parser.add_argument("--model", default=MODEL, help=f"OpenAI model (default {MODEL})")
    args = parser.parse_args()

    sentiment, keywords, entities, stats, book_meta = load_inputs()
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
        context = build_book_context(title_id, sentiment, keywords, entities, stats, book_meta)
        row = stats.loc[stats.title_id == title_id].iloc[0]
        neg_count = len(context["negative_content_aspects"])
        verdict = calculate_stock_verdict(
            rating_mean=context["rating_mean"],
            review_count=context["review_count"],
            overall_net_sentiment=context["overall_net_sentiment"],
            rating_std=context["rating_std"],
            negative_content_aspect_count=neg_count,
        )

        print(f"\n{'=' * 70}\n{context['title']}  "
              f"({context['review_count']:,} reviews, {context['rating_mean']}/5)\n{'=' * 70}")
        print(f"Verdict: {verdict['verdict']}")
        for reason in verdict["reasons"]:
            print(f"  - {reason}")

        if args.dry_run:
            print(json.dumps(context, indent=2, ensure_ascii=False))
            continue

        report = generate_report(context, client, args.model)
        word_count = len(report.split())
        print(f"\n{report}\n(word count: {word_count})")
        rows.append({
            "title_id": title_id,
            "title": context["title"],
            "report": report,
            "verdict": verdict["verdict"],
        })

    if rows:
        out = PROCESSED_DIR / "staff_pick_reports.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nWrote {len(rows)} reports to {out}")
