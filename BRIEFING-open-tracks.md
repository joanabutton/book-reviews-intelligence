# Briefing: two open tracks (NER · Keyword extraction)

For whoever picks these up. Both are unassigned, unblocked, and independent of each other — two people could take one each and never touch the same file.

---

## Before you write any code

**1. Pull `main` first. This is not optional.**

```bash
git checkout main
git pull
```

The curated-title work landed on `main` only on 20 July. Before that, `main` held an older title selection that ranked books statistically and surfaced five political polemics (*Unfit for Command*, *How to Talk to a Liberal*, *Fascinating Womanhood*…). A teammate already ran an entire pipeline stage against that stale data and the whole run had to be thrown away — through no fault of his own, the corrected data simply hadn't been pushed yet.

Check you have the right data before starting:

```bash
python -c "import pandas as pd; print(pd.read_csv('data/processed/reviews_selected.csv').title.unique())"
```

You should see **six fantasy/children's titles** — Harry Potter, Lord of the Rings, A Feast for Crows, Alice in Wonderland, Wizard of Oz, Narnia. If you see anything about John Kerry or Ann Coulter, you are on old data — pull again.

**2. Set up.**

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**3. Know which text column to use.**

`reviews_selected.csv` has three text columns. Using the wrong one will quietly wreck your results:

| Column | What it is | Use it for |
|---|---|---|
| `review_text` | raw scraped text | ❌ don't — 34% have broken sentence boundaries |
| **`review_text_clean`** | HTML unescaped, contractions expanded, boundaries repaired, **casing and punctuation preserved** | ✅ **both of these tracks** |
| `review_text_normalized` | also lowercased, stopwords removed, lemmatized | ❌ only for TF-IDF/BoW |

Both tracks below use **`review_text_clean`**. spaCy and KeyBERT are pretrained on natural text — lowercasing and stripping stopwords makes them *worse*, not better.

---

## Track A — Named Entity Recognition (`src/ner.py`)

**Branch:** `feature/ner` · **Library:** spaCy · **Goal:** pull characters, places, authors and series names out of review text.

### Output schema (already agreed — don't change it)

`title_id, review_id, entity_text, entity_type, start_char, end_char`

### Skeleton

```python
import pandas as pd
import spacy

def extract_entities(reviews: pd.DataFrame, text_col: str = "review_text_clean") -> pd.DataFrame:
    nlp = spacy.load("en_core_web_sm")
    texts = reviews[text_col].fillna("").astype(str).tolist()

    rows = []
    # nlp.pipe is much faster than calling nlp() per row — use it
    for (_, review), doc in zip(reviews.iterrows(), nlp.pipe(texts, batch_size=200)):
        for ent in doc.ents:
            rows.append({
                "title_id":    review["title_id"],
                "review_id":   review["review_id"],
                "entity_text": ent.text,
                "entity_type": ent.label_,
                "start_char":  ent.start_char,
                "end_char":    ent.end_char,
            })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    reviews = pd.read_csv("data/processed/reviews_selected.csv")
    entities = extract_entities(reviews)
    entities.to_csv("data/processed/entities.csv", index=False)
    print(f"{len(entities):,} entities from {len(reviews):,} reviews")
```

### Things that will come up

- **spaCy's labels are generic**, not book-specific: `PERSON`, `GPE` (countries/cities), `ORG`, `WORK_OF_ART`, `DATE`. There is no "character" or "fictional place" label. Expect Hogwarts to come back as `ORG` or `GPE`, and Aslan as `PERSON`. That is normal — decide how to map spaCy labels onto the categories the report actually needs, and **write down that mapping**, it's a good slide.
- **Filter noise before reporting.** Raw NER output will include `DATE`, `CARDINAL`, `ORDINAL` and similar, which are useless here. Keeping only `PERSON`, `GPE`, `LOC`, `ORG`, `WORK_OF_ART` is a reasonable first pass.
- **Count entities per title, not per review**, for the staff-pick report — the interesting output is "the 10 characters readers mention most for this book".
- Author names survive cleaning intact (`J.R.R. Tolkien`, `C.S. Lewis`, `G.R.R. Martin`) — there's a specific fix in `text_processing.py` protecting them. If you see `YOU.S.A.` or mangled initials, something is wrong; say so.

---

## Track B — Keyword extraction (`src/keyword_extraction.py`)

**Branch:** `feature/keyword-extraction` · **Library:** KeyBERT · **Goal:** surface the terms and phrases readers actually use about each book.

### Why this one is worth extra marks

`src/representation.py` already produces a **TF-IDF** keyword baseline for the same six books (`data/processed/tfidf_top_terms.csv`). KeyBERT is embedding-based. Putting the two side by side is exactly the Bag-of-Words → Word Embeddings progression from the Text Representation lecture, demonstrated on our own data. **That comparison is a results slide** — please produce it, not just the raw keywords.

### Output schema (already agreed)

`title_id, review_id, keyword, score, rank`

### Skeleton

```python
import pandas as pd
from keybert import KeyBERT

def extract_keywords(reviews: pd.DataFrame, top_n: int = 10,
                     text_col: str = "review_text_clean") -> pd.DataFrame:
    kw_model = KeyBERT()

    rows = []
    for _, review in reviews.iterrows():
        keywords = kw_model.extract_keywords(
            str(review[text_col]),
            keyphrase_ngram_range=(1, 2),   # unigrams + bigrams, matches the TF-IDF baseline
            stop_words="english",
            top_n=top_n,
        )
        for rank, (keyword, score) in enumerate(keywords, start=1):
            rows.append({
                "title_id":  review["title_id"],
                "review_id": review["review_id"],
                "keyword":   keyword,
                "score":     round(float(score), 4),
                "rank":      rank,
            })
    return pd.DataFrame(rows)
```

### Things that will come up

- **Start small.** KeyBERT runs a transformer per document; 9,035 reviews on CPU will take a long time. Use `reviews.head(200)` while developing, and only then decide whether to run the lot.
- **For the TF-IDF comparison, aggregate first.** `representation.py` treats *each book* as one document (6 documents total). To compare like with like, concatenate each title's reviews into one string and run KeyBERT over those 6 documents — that's fast and directly comparable. Per-review keywords (the schema above) are the separate, slower deliverable.
- **First run downloads a sentence-transformers model** (a few hundred MB), then caches.
- **Expect generic words to show up in both methods** — `book`, `read`, `story`. In TF-IDF that's a known limitation (with only 6 documents, IDF barely discriminates). Check whether KeyBERT handles it better; if it does, **that's your finding** and it's exactly what the lecture predicts.

---

## Git workflow (same for everyone on this project)

Nobody commits to `main` directly. Every change goes: branch → commit → push → Pull Request → merge.

```bash
git checkout main && git pull              # always start fresh
git checkout -b feature/ner                # or feature/keyword-extraction
# ... write code ...
git add -A
git commit -m "Implement NER over review text"
git push -u origin feature/ner
gh pr create                               # or click "Compare & pull request" on GitHub
```

**Push every day you work, even if unfinished.** An incomplete branch costs nothing. Work sitting only on your laptop is what caused the wasted pipeline run described at the top of this file.

## Done means

- [ ] Module runs standalone: `python src/ner.py` (or `keyword_extraction.py`)
- [ ] Output CSV in `data/processed/` with **exactly** the agreed columns
- [ ] Every row carries `title_id` and `review_id` so it joins to the other stages
- [ ] Reads `review_text_clean`, not `review_text`
- [ ] Sanity check done: results are recognisably book-specific (Hogwarts/Frodo/Aslan — not generic praise words). Eyeball 20 rows before saying it works.
- [ ] A short note on what you found and what surprised you — for the slides
- [ ] Branch pushed and PR opened

## Where to read more

- `README.md` — pipeline overview, the six workflow stages, full data schema
- `progress/07-summary-and-key-issues.md` — best single overview of the project and every problem hit so far
- `data/processed/README_sentiment.md` — how the sentiment track was built, as a worked example
