"""
ner.py
======
Named entity recognition over review text (characters, places, authors,
series names) to support downstream keyword/aspect analysis.

Owner: feature/ner

Consumes Stage 2 output
-----------------------
Reads `review_text_clean` from `data/processed/reviews_selected.csv` --
HTML unescaped, contractions expanded, sentence boundaries repaired, but
casing and punctuation preserved. spaCy is pretrained on natural text, so
the lowercased/stopword-stripped `review_text_normalized` column would
only hurt entity detection (e.g. "hogwarts" without a capital is a much
weaker signal for PROPN-based NER than "Hogwarts").

spaCy's labels are generic, not book-specific
----------------------------------------------
There is no "fictional character" or "fictional place" label. Expect
Hogwarts to come back as GPE or ORG, and Aslan as PERSON -- spaCy has no
way to know they're fictional. ENTITY_TYPES_KEPT below is the first-pass
filter: PERSON/GPE/LOC/ORG/WORK_OF_ART survive because they're the labels
that can plausibly hold a character, place, or series name; DATE,
CARDINAL, ORDINAL and the like are dropped as noise for this report.

Book self-reference is a second, separate filter
---------------------------------------------------
Even restricted to those five types, the most-mentioned "entity" for any
book is reliably its own title and author -- "Harry Potter", "J.K.
Rowling", "Harry" top the raw count for that book by construction, since
nearly every review names the book it's reviewing. That is not a finding
for a staff-pick report; it just repeats the label. `top_entities_by_title`
optionally takes a `title_author_map` (see `utils.build_title_author_stopwords`)
and drops any entity mention where every one of its words is the book's
own title/author -- so "Harry Potter" and "J.K. Rowling" are dropped,
while "Hogwarts", "Hagrid" and "Ron" (genuinely distinctive) survive.
"""

import pandas as pd
import spacy

from utils import build_title_author_stopwords, term_is_excluded

MODEL_NAME = "en_core_web_sm"

# Sentences per nlp.pipe() batch, mirroring the batching approach in
# sentiment.py -- scoring 9k+ reviews one at a time is far slower.
BATCH_SIZE = 200

# Labels worth keeping for a "characters/places/orgs mentioned" report.
# DATE, CARDINAL, ORDINAL, MONEY, etc. are dropped as noise.
ENTITY_TYPES_KEPT = {"PERSON", "GPE", "LOC", "ORG", "WORK_OF_ART"}

_nlp = None  # lazy-loaded so importing this module doesn't force a model load


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(MODEL_NAME)
    return _nlp


def extract_entities(reviews: pd.DataFrame, text_col: str = "review_text_clean") -> pd.DataFrame:
    """Run NER over a DataFrame of reviews and return one row per entity mention.

    Input: DataFrame with title_id, review_id, and `text_col`.
    Output: DataFrame with title_id, review_id, entity_text, entity_type,
    start_char, end_char -- one row per entity mention found, restricted
    to ENTITY_TYPES_KEPT.
    """
    nlp = _get_nlp()
    texts = reviews[text_col].fillna("").astype(str).tolist()

    rows = []
    # nlp.pipe is much faster than calling nlp() per row -- use it.
    for (_, review), doc in zip(reviews.iterrows(), nlp.pipe(texts, batch_size=BATCH_SIZE)):
        for ent in doc.ents:
            if ent.label_ not in ENTITY_TYPES_KEPT:
                continue
            rows.append({
                "title_id": review["title_id"],
                "review_id": review["review_id"],
                "entity_text": ent.text,
                "entity_type": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            })
    return pd.DataFrame(rows, columns=[
        "title_id", "review_id", "entity_text", "entity_type", "start_char", "end_char",
    ])


def top_entities_by_title(entities: pd.DataFrame, top_n: int = 10,
                           title_author_map: dict | None = None) -> pd.DataFrame:
    """Most-mentioned entities per title, counted per review (not per raw mention).

    A character named twice in the same review counts once for that
    review -- this is "how many readers mentioned Hogwarts", not "how many
    times was Hogwarts typed", which is the number the staff-pick report
    actually wants.

    `title_author_map` (title_id -> exclude word set, from
    `utils.build_title_author_stopwords`) drops entities that are just
    the book's own title/author -- e.g. "Harry Potter", "J.K. Rowling" --
    before ranking, since those top every book's raw count by
    construction and are not a finding. Pass None to skip this filter
    (kept optional so existing callers/tests that don't have a reviews
    frame handy still work unchanged).
    """
    per_review = entities.drop_duplicates(["title_id", "review_id", "entity_text", "entity_type"])
    counts = (
        per_review.groupby(["title_id", "entity_text", "entity_type"])
        .size()
        .reset_index(name="mention_count")
        .sort_values(["title_id", "mention_count"], ascending=[True, False])
    )

    if title_author_map:
        keep = [
            not term_is_excluded(row.entity_text, title_author_map.get(row.title_id, set()))
            for row in counts.itertuples(index=False)
        ]
        counts = counts[keep]

    return counts.groupby("title_id").head(top_n).reset_index(drop=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="NER pipeline over review text")
    parser.add_argument(
        "--input",
        default="data/processed/reviews_selected.csv",
        help="CSV with title_id, review_id, review_text_clean",
    )
    parser.add_argument("--output-dir", default="data/processed", help="Where to write the output CSVs")
    parser.add_argument("--limit", type=int, help="Run on only the first N reviews (for a quick smoke test)")
    args = parser.parse_args()

    reviews_df = pd.read_csv(args.input)
    if args.limit:
        reviews_df = reviews_df.head(args.limit)

    print(f"NER -- extracting entities from {len(reviews_df):,} reviews")
    entities_df = extract_entities(reviews_df)
    print(f"  found {len(entities_df):,} entity mentions "
          f"(kept types: {', '.join(sorted(ENTITY_TYPES_KEPT))})")

    title_author_map = build_title_author_stopwords(reviews_df)
    top_df = top_entities_by_title(entities_df, title_author_map=title_author_map)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entities_df.to_csv(output_dir / "entities.csv", index=False)
    top_df.to_csv(output_dir / "entities_top_by_title.csv", index=False)

    print(f"Wrote {len(entities_df):,} entity rows to {output_dir}/entities.csv")
    print(f"Wrote top-{10} entities per title to {output_dir}/entities_top_by_title.csv")
