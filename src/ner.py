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

Normalization: the same entity, counted as several different strings
------------------------------------------------------------------------
spaCy's span boundaries and type assignment are inconsistent enough that
the SAME real-world mention gets fragmented across several distinct rows
if entity_text is grouped on verbatim (case-sensitive) equality. Found in
this project's own data:

- Leading-article inconsistency: "the White Witch" (83 mentions) vs
  "White Witch"; "the Wizard of Oz" (36) vs "The Wizard of Oz" (50) --
  spaCy sometimes includes the article in the span, sometimes not, for
  the same underlying reference.
- Casing variants: "A Feast for Crows" / "A FEAST FOR CROWS" / "A Feast
  For Crows" / "A Feast of Crows" all counted separately, each diluting
  the others' true mention count.
- Type inconsistency for identical text: "A Feast for Crows" tagged ORG
  in some mentions, WORK_OF_ART in others -- the same string reported
  twice under different type columns.
- Malformed short fragments: bare 2-letter tokens like "HP" (79), "UK"
  (67), "US" (38), "JK" (7) -- almost never a useful character/place
  signal for a bookshop, mostly abbreviations or unrelated real-world
  place codes.

`top_entities_by_title` now normalizes before counting: strips a leading
article, groups case-insensitively (picking the most frequent exact
casing as the display form), resolves type by majority vote across all
of that entity's mentions, and drops fragments of 2 characters or fewer.
Also assigns a coarse ENTITY_TYPE_GROUP ("People" / "Places" / "Works / institutions")
for grouped display, since a flat list mixing Ron, Hogwarts and "A
Storm of Swords" together is harder to scan than three short grouped
lists.

Frequency is not sentiment
------------------------------
A high mention count means readers talk about this entity often -- it
says nothing about whether they like it. "Cersei" appearing frequently
in a Feast for Crows review does not mean readers like or dislike
Cersei; pair this table with the aspect-sentiment view, never read
mention count alone as an opinion signal.
"""

import re

import pandas as pd
import spacy

from utils import REVIEW_BOILERPLATE_STOPWORDS, build_title_author_stopwords, term_is_excluded

MODEL_NAME = "en_core_web_sm"

# Sentences per nlp.pipe() batch, mirroring the batching approach in
# sentiment.py -- scoring 9k+ reviews one at a time is far slower.
BATCH_SIZE = 200

# Labels worth keeping for a "characters/places/orgs mentioned" report.
# DATE, CARDINAL, ORDINAL, MONEY, etc. are dropped as noise.
ENTITY_TYPES_KEPT = {"PERSON", "GPE", "LOC", "ORG", "WORK_OF_ART"}

# Coarse grouping for display -- "group entities by useful type" reads
# more easily as three short lists (who / where / other) than one long
# flat ranking mixing characters, places and book titles together.
ENTITY_TYPE_GROUP = {
    "PERSON": "People",
    "GPE": "Places",
    "LOC": "Places",
    "ORG": "Works / institutions",
    "WORK_OF_ART": "Works / institutions",
}

# Drop entity text this short after normalization -- almost always a bare
# abbreviation (HP, UK, US, JK) rather than a genuine character/place.
MIN_ENTITY_LENGTH = 3

_LEADING_ARTICLE_RE = re.compile(r"^(the|a|an)\s+", re.IGNORECASE)

# Stray leading/trailing punctuation spaCy sometimes folds into a span --
# found in this project's own data across several titles: a leading quote
# mark carried over from quoted dialogue/title mentions ('"The Hobbit'),
# a trailing exclamation mark from an excited sentence ('Jaime Lannister!'),
# a trailing dash ('Queen of Hearts -'). None of these are part of the
# actual name.
_EDGE_PUNCT_RE = re.compile(r'^[\'"“”‘’\-–—(),.!?:;]+'
                            r'|[\'"“”‘’\-–—(),.!?:;]+$')
# A trailing bare number spaCy occasionally swept into the span from
# adjacent text ("Robert Jordan 5") -- not part of the name either.
_TRAILING_NUMBER_RE = re.compile(r"\s+\d+$")


def _normalize_entity_text(text: str) -> str:
    """
    Strip stray edge punctuation, a trailing bare number, and a leading
    article spaCy inconsistently includes in the span -- in that order,
    so a leading-quoted title like '"The Hobbit' first loses the quote
    ('The Hobbit'), then the article ('Hobbit'), consistent with how any
    other title's leading article is already stripped.
    """
    text = str(text).strip()
    text = _EDGE_PUNCT_RE.sub("", text).strip()
    text = _TRAILING_NUMBER_RE.sub("", text).strip()
    text = _LEADING_ARTICLE_RE.sub("", text).strip()
    return text


# Matches "X & Y", "X and Y", "X, Y" -- spaCy occasionally spans a whole
# conjunction of two names as one entity (e.g. "Ron Weasley & Hermione
# Granger", "Dursleys, Snape"). Such a span's word set is a strict
# SUPERSET of each individual name's word set, which looks identical to a
# genuine "fuller form" (like "Cowardly Lion" over "Lion") to a pure
# word-subset check -- but it names two different entities, not one, and
# must never be allowed to absorb either name's count into itself.
_COMPOUND_RE = re.compile(r"\s&\s|\s+and\s+|,", re.IGNORECASE)


def _looks_like_compound(text: str) -> bool:
    return bool(_COMPOUND_RE.search(text))


def _looks_malformed(text: str) -> bool:
    """
    Drop entity spans that are clearly a broken/truncated capture rather
    than a real name -- found in this project's own data: an unmatched
    parenthesis ("Frodo (Arrington", a fragment of a photo-credit caption
    spaCy folded into the span) and a spaced dash mid-string ("Alan Lee -
    each", the start of a sentence continuing past the actual name).
    Genuine names don't contain either pattern.
    """
    if text.count("(") != text.count(")"):
        return True
    if re.search(r"\s[-–—]\s", text):
        return True
    return False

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


def _merge_partial_names(counts: pd.DataFrame) -> pd.DataFrame:
    """
    Fold a partial-name entity into its fuller form for the same title --
    e.g. Wizard of Oz's "Lion" (14 mentions) and "Cowardly Lion" (19) are
    the same character, split by how much of the name spaCy's span
    happened to capture. "Normalise partial or alternate names."

    Conservative on purpose, to avoid wrong merges: only merges within
    the same type_group (reduces cross-category false positives), and
    only on a WHOLE-WORD strict-subset match ("Lion" is a subset of the
    word-set {"cowardly", "lion"}) -- a raw substring check alone would
    wrongly fold "Ape" into "Cape" or "Ron" into "Aaron".

    Runs against a word->row inverted index rather than comparing every
    entity to every other one: a naive all-pairs loop is O(n^2) per title,
    and this project's own data has titles with 2,500+ distinct raw
    entity strings before the top-N cut is applied (the merge has to run
    on the full long-tail, since a fragment can outrank its fuller form
    before merging) -- confirmed to hang for minutes on real data before
    this fix. Restricting comparisons to entities that share at least one
    word bounds the work to the candidates that could plausibly be a
    subset match, without changing which merges are found.
    """
    merged = []
    for title_id, group in counts.groupby("title_id"):
        group = group.sort_values("mention_count", ascending=False).reset_index(drop=True)
        texts = group["entity_text"].tolist()
        word_sets = [set(t.lower().split()) for t in texts]
        type_groups = group["type_group"].tolist()
        mention_counts = group["mention_count"].tolist()

        word_index: dict[str, list[int]] = {}
        for idx, words in enumerate(word_sets):
            for w in words:
                word_index.setdefault(w, []).append(idx)

        absorbed = set()
        for i in range(len(group)):
            if i in absorbed or not word_sets[i] or _looks_like_compound(texts[i]):
                continue
            candidates = set()
            for w in word_sets[i]:
                candidates.update(word_index[w])
            candidates.discard(i)
            for j in candidates:
                if j in absorbed or not word_sets[j]:
                    continue
                if type_groups[j] != type_groups[i]:
                    continue
                if word_sets[j] < word_sets[i]:  # strict subset -> j is a fragment of i
                    mention_counts[i] += mention_counts[j]
                    absorbed.add(j)
        group["mention_count"] = mention_counts
        merged.append(group[~group.index.isin(absorbed)])
    return pd.concat(merged, ignore_index=True) if merged else counts


def top_entities_by_title(entities: pd.DataFrame, top_n: int = 10,
                           title_author_map: dict | None = None) -> pd.DataFrame:
    """Most-mentioned entities per title, counted per review (not per raw mention).

    A character named twice in the same review counts once for that
    review -- this is "how many readers mentioned Hogwarts", not "how many
    times was Hogwarts typed", which is the number the staff-pick report
    actually wants.

    Normalizes before counting (see the module docstring for the concrete
    duplicates this catches): strips a leading article, groups
    case-insensitively, and resolves entity_type by majority vote across
    all of an entity's mentions -- so "the White Witch"/"White Witch" and
    "A Feast for Crows" (ORG)/"A Feast for Crows" (WORK_OF_ART) each
    become one row with one combined count, not two diluted ones. Also
    drops fragments of MIN_ENTITY_LENGTH characters or fewer (bare
    abbreviations like "HP", "UK").

    `title_author_map` (title_id -> exclude word set, from
    `utils.build_title_author_stopwords`) drops entities that are just
    the book's own title/author -- e.g. "Harry Potter", "J.K. Rowling" --
    before ranking, since those top every book's raw count by
    construction and are not a finding. Pass None to skip this filter
    (kept optional so existing callers/tests that don't have a reviews
    frame handy still work unchanged).

    Output columns: title_id, entity_text, entity_type, type_group,
    mention_count.
    """
    per_review = entities.copy()
    per_review["entity_text"] = per_review["entity_text"].map(_normalize_entity_text)
    per_review = per_review[per_review["entity_text"].str.len() > MIN_ENTITY_LENGTH]
    # Drop spans that are clearly a broken/truncated capture (unmatched
    # parenthesis, a spaced dash mid-string) rather than a real name --
    # see _looks_malformed()'s docstring for the concrete cases found in
    # this project's own data ("Frodo (Arrington", "Alan Lee - each").
    per_review = per_review[~per_review["entity_text"].map(_looks_malformed)]
    per_review["_key"] = per_review["entity_text"].str.lower()

    # One row per (review, normalized entity) -- collapses same-review
    # repeats AND same-review casing/type variants into a single mention.
    per_review = per_review.drop_duplicates(["title_id", "review_id", "_key"])

    counts = (
        per_review.groupby(["title_id", "_key"])
        .size()
        .reset_index(name="mention_count")
    )
    # Display form = the most frequent exact casing for that key; display
    # type = the most frequent entity_type for that key (majority vote).
    display_form = per_review.groupby(["title_id", "_key"])["entity_text"].agg(lambda s: s.value_counts().idxmax())
    display_type = per_review.groupby(["title_id", "_key"])["entity_type"].agg(lambda s: s.value_counts().idxmax())

    counts = (
        counts.merge(display_form.rename("display_text"), on=["title_id", "_key"])
        .merge(display_type.rename("entity_type"), on=["title_id", "_key"])
        .drop(columns="_key")
        .rename(columns={"display_text": "entity_text"})
    )
    counts["type_group"] = counts["entity_type"].map(ENTITY_TYPE_GROUP).fillna("Works / institutions")
    counts = _merge_partial_names(counts)
    counts = counts.sort_values(["title_id", "mention_count"], ascending=[True, False])

    # Same generic review/retail-platform boilerplate excluded from TF-IDF
    # and KeyBERT (utils.REVIEW_BOILERPLATE_STOPWORDS) applies here too --
    # "Kindle" and "Amazon" are entities spaCy genuinely detects (GPE/ORG),
    # but they're retail-platform noise, not a character or place in the
    # book, and nothing previously stopped them appearing in this list.
    keep = [not term_is_excluded(row.entity_text, REVIEW_BOILERPLATE_STOPWORDS) for row in counts.itertuples(index=False)]
    counts = counts[keep]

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
