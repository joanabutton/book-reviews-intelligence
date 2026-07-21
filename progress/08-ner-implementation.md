# 08 — Named entity recognition (`feature/ner`)

**Date:** 2026-07-21

## What prompted this

`src/ner.py` was a stub (`raise NotImplementedError`) with a docstring noting it was blocked on the shared data schema. That schema had since been agreed and written down in `BRIEFING-open-tracks.md` — Track A of two open, unassigned, independent tracks (NER and keyword extraction) left for whoever picked them up next after [06](06-workflow-alignment.md) and [07](07-summary-and-key-issues.md).

## Before writing any code

Per the briefing's own warning — a teammate had previously burned a full pipeline run against a stale `main` that still held the old, statistically-selected title list (including political-polemic titles that were later rejected) — the branch was cut from a fresh `main` and the title list was checked before doing anything else:

```
git checkout main && git pull
git checkout -b feature/ner
```

```python
reviews_selected.csv → title.unique()
# A Feast for Crows, Alice's Adventures in Wonderland, Harry Potter and the
# Sorcerer's Stone, The Lion the Witch and the Wardrobe, The Lord of the
# Rings, The Wonderful Wizard of Oz
```

Six fantasy/children's titles, 9,035 rows — the correct, curated dataset. Good to proceed.

`en_core_web_sm` was not yet installed in the project's `venv` despite being in `requirements.txt`; installed with `python -m spacy download en_core_web_sm` before running anything.

## What was built

`extract_entities(reviews, text_col="review_text_clean")` — runs `nlp.pipe()` (batched, not per-row) over every review's cleaned text and returns one row per entity mention, in the schema agreed in the briefing and **not otherwise changed**:

```
title_id, review_id, entity_text, entity_type, start_char, end_char
```

Reads `review_text_clean`, not `review_text_normalized` — spaCy is pretrained on natural, cased text; the normalized column (lowercased, stopwords stripped, lemmatized) exists for TF-IDF and would only weaken NER. This mirrors the reasoning already documented for `sentiment.py` in [06](06-workflow-alignment.md).

Unlike `sentiment.py`, this module reads `reviews_selected.csv` directly rather than `sentences.csv` — the agreed schema is per-*review* (`review_id`, no `sentence_id`), so there was no reason to consume the Stage 2 sentence split.

**Entity-type filter.** spaCy's labels are generic — there is no "fictional character" or "fictional place" label, so Hogwarts and Aslan come back under whatever generic label the model guesses from context. `ENTITY_TYPES_KEPT = {PERSON, GPE, LOC, ORG, WORK_OF_ART}` is the first-pass filter; `DATE`, `CARDINAL`, `ORDINAL`, `MONEY` and similar are dropped as noise for this report.

**`top_entities_by_title()`** — added beyond the briefing's skeleton. Counts each entity once per *review* it appears in (not once per raw mention), because the report question is "how many readers mentioned Hogwarts", not "how many times was the string 'Hogwarts' typed" — a review that says a character's name three times shouldn't outweigh three reviews that each say it once.

## Sanity-checking before trusting the output

Per the briefing's own "Done means" checklist — eyeball the results, confirm they're recognisably book-specific rather than generic praise words — entities were checked at two points:

1. A 200-review smoke test (all from one title) surfaced `Cersei, Arya, Brienne, Jaime, Sansa, Westeros` — correct *A Feast for Crows* characters and places, immediately.
2. A stratified sample (80 reviews × 6 titles) confirmed the same held everywhere: `Aslan`/`Narnia` (Narnia), `Tolkien`/`Middle Earth` (LOTR), `Alice`/`Wonderland` (Alice), `Dorothy`/`L. Frank Baum` (Oz), `Harry Potter`/`Hogwarts`/`J.K. Rowling` (Harry Potter).

Author names also survived intact — `J.K. Rowling`, `L. Frank Baum`, `C.S. Lewis` — confirming the acronym-protection fix documented in [06](06-workflow-alignment.md) (`_protect_acronyms()` in `text_processing.py`) is doing its job; none of the mangled `YOU.S.A.`-style output that fix exists to prevent showed up anywhere.

## Full run

```
python src/ner.py
```

9,035 reviews → **39,794 entity mentions**, written to `data/processed/entities.csv` (full mention-level table) and `data/processed/entities_top_by_title.csv` (top 10 per title, per the briefing's "count per title, not per review" instruction).

| Entity type | Count |
|---|---|
| PERSON | 20,416 |
| ORG | 12,312 |
| GPE | 3,912 |
| WORK_OF_ART | 2,291 |
| LOC | 863 |

## Results worth putting on slides

Top entities came back unambiguously book-specific for all six titles, e.g.:

| Title | Top entities (mentions) |
|---|---|
| Harry Potter and the Sorcerer's Stone | Harry Potter (1,616), Harry (1,035), Hogwarts (313), J.K. Rowling (250) |
| The Lord of the Rings | Tolkien (566+203 across labels), Rings (502), Hobbit (238), Middle Earth (146) |
| A Feast for Crows | Martin (531+418), Cersei (208), Brienne (183+173), Arya (168) |
| The Lion, the Witch and the Wardrobe | Narnia (163), Aslan (105), Lucy (94), C.S. Lewis (65) |
| Alice's Adventures in Wonderland | Wonderland (152), Alice (140+70+29), Lewis Carroll (55) |
| The Wonderful Wizard of Oz | Dorothy (77), L. Frank Baum (31), Kansas (26) |

**The label-mapping finding is the most slide-worthy part.** The same entity routinely splits across multiple generic labels depending on sentence context — spaCy has no way to know these are fictional:

- `Brienne` → `GPE` (183) and `PERSON` (173), roughly evenly
- `Tolkien` → `ORG` (566) and `PERSON` (203)
- `Frodo`, `Hogwarts`, `Witch` (Narnia) → labelled `ORG` despite clearly being a character/place

This is exactly the mapping problem the briefing flagged in advance ("decide how to map spaCy labels onto the categories the report actually needs, and write down that mapping — it's a good slide"). The practical takeaway for anyone consuming `entities.csv`: aggregate by `entity_text` across `entity_type` when ranking "who/what readers talk about most" per title, rather than trusting any single label — the type split is a spaCy artifact, not a meaningful distinction between mentions of the same thing.

## Still open

- No manual correction of the `PERSON`/`GPE`/`ORG` splits above — reported as-is with the aggregation caveat, rather than hand-building a book-specific label override map. Worth deciding whether that's in scope before the presentation.
- A written note on findings/surprises for the slides beyond what's captured here.
- Branch not yet pushed / PR not yet opened.
