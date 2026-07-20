"""
text_processing.py
==================

Purpose
-------
Stage 2 of the NLP workflow taught in class: turning raw review text into
pre-processed text. The lecture's Text Processing pipeline is a fixed
four-step chain, and this module implements it in that order:

    Raw text -> Text Cleaning -> Sentence Splitting -> Tokenization
             -> Normalization -> Pre-Processed text

Why this module exists
----------------------
`data_prep.py::clean_reviews()` is *record* cleaning, not *text* cleaning:
it deduplicates rows, generates ids, and splits the helpfulness column,
but it never touches the characters inside `review_text`. Everything
downstream (NER, keyword extraction, aspect tagging, sentiment) was
therefore about to run on raw scraped text.

Measured on `data/processed/reviews_selected.csv` (9,035 rows) before
this module existed:

    32.4%  (2,930)  missing space after a sentence period ("spotlight.Loved it!")
    66.1%  (5,976)  contractions ("don't", "I've")
     7.6%    (688)  HTML entities ("&quot;", "&amp;")
    16.3%  (1,477)  ALL-CAPS words

The first of these is a blocking defect rather than a cosmetic one. The
aspect-tagging design in the README keys on `sentence_text`, so
per-aspect sentiment depends on sentence splitting working. Without the
repair in `clean_text()`, a third of reviews mis-split and two sentences
(carrying two different aspects) silently merge into one. The Text
Processing study guide flags exactly this hazard: sentence splitting "is
not trivial due to the use of the full stop character".

Two text tracks, not one
------------------------
The study guide is explicit that "the steps of processing the textual
data depend on the use cases" -- its own example being that you should
not strip emojis before sentiment analysis, because they carry the
sentiment.

The same caution applies here in a stronger form: aggressive
normalization (lowercasing, stopword removal, lemmatization) *degrades*
transformer models, which are pretrained on natural text and bring their
own subword tokenizer. But TF-IDF needs exactly that normalization to
avoid treating "Books", "books" and "book" as three separate features.

One column cannot serve both, so this module produces two:

    review_text_clean       cleaning only; natural casing and function
                            words preserved
                            -> transformers sentiment, spaCy NER,
                               KeyBERT, LLM report

    review_text_normalized  cleaning + lowercase + stopwords removed
                            + lemmatized
                            -> TF-IDF / Bag-of-Words (representation.py)

Usage
-----
Called from `data_prep.py`'s pipeline. To run standalone against the
already-processed reviews:

    python src/text_processing.py
"""

import html
import re
from pathlib import Path

import pandas as pd

# Imported lazily inside _get_* helpers: spaCy model loading and the NLTK
# corpus downloads are slow enough that importing this module for a single
# `clean_text()` call should not pay for them.
_SENTENCIZER = None
_LEMMATIZER = None
_STOPWORDS = None
_STEMMER = None

# Cleaning patterns, applied in the order defined in `clean_text()`.
_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_WHITESPACE = re.compile(r"\s+")

# The sentence-boundary repair. Matches a lowercase letter, a sentence-ending
# punctuation mark (optionally followed by a closing quote or bracket), then an
# uppercase letter with no space between -- i.e. "spotlight.Loved", 'end."Next'.
# The second alternative catches the bracket-only variant, "really)If", which
# accounts for a further 268 reviews.
#
# Two deliberate restrictions:
#   - *lowercase* is required before the punctuation, so initials and acronyms
#     are left alone: "J.R.R.Tolkien" and "U.S.A." have uppercase before the
#     period and therefore never match.
#   - the bracket-only alternative excludes a bare apostrophe, so names like
#     "d'Artagnan" are not split into "d' Artagnan".
_MISSING_SENTENCE_SPACE = re.compile(r"""([a-z][.!?]["')\]]?|[a-z][)\]])([A-Z])""")
# Group-free twin of the above, for boolean counting -- pandas warns when a
# pattern with capture groups is passed to `.str.contains()`.
_MISSING_SENTENCE_SPACE_TEST = re.compile(r"""(?:[a-z][.!?]["')\]]?|[a-z][)\]])[A-Z]""")

# Dotted acronyms and initials: "U.S.A.", "J.R.R.", "e.g.". Masked before
# contraction expansion runs -- see `_protect_acronyms()` for why.
_ACRONYM = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_ACRONYM_PLACEHOLDER = "@@{}@@"


def _get_sentencizer():
    """spaCy blank pipeline with only the rule-based sentencizer.

    A blank pipeline is used rather than `en_core_web_sm` because sentence
    splitting here needs no statistical parse -- the sentencizer is the
    punctuation-based approach the study guide describes, and skipping the
    model makes this step roughly an order of magnitude faster over 9k reviews.
    """
    global _SENTENCIZER
    if _SENTENCIZER is None:
        import spacy

        _SENTENCIZER = spacy.blank("en")
        _SENTENCIZER.add_pipe("sentencizer")
    return _SENTENCIZER


def _get_lemmatizer():
    """spaCy `en_core_web_sm` with parser and NER disabled.

    The tagger is kept because the lemmatizer needs POS to disambiguate
    (the guide's own example: 'better' -> 'good' requires knowing it is an
    adjective). Parser and NER are dead weight for normalization.
    """
    global _LEMMATIZER
    if _LEMMATIZER is None:
        import spacy

        _LEMMATIZER = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _LEMMATIZER


def _get_stopwords() -> set[str]:
    """NLTK English stopword list, as named in the study guide.

    Downloads the corpus on first use so a fresh clone works after a plain
    `pip install -r requirements.txt`.
    """
    global _STOPWORDS
    if _STOPWORDS is None:
        import nltk
        from nltk.corpus import stopwords

        try:
            stopwords.words("english")
        except LookupError:
            nltk.download("stopwords", quiet=True)

        _STOPWORDS = set(stopwords.words("english"))
    return _STOPWORDS


def _get_stemmer():
    """NLTK Snowball stemmer -- the guide's stated choice (improved Porter)."""
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import SnowballStemmer

        _STEMMER = SnowballStemmer("english")
    return _STEMMER


# --------------------------------------------------------------------------
# Step 2a -- Text Cleaning
# --------------------------------------------------------------------------


def _protect_acronyms(text: str) -> tuple[str, list[str]]:
    """
    Replace dotted acronyms with placeholders, returning the originals.

    The `contractions` library also expands texting slang, including
    "u" -> "you" and "r" -> "are". Applied naively this corrupts dotted
    acronyms: "U.S.A." becomes "YOU.S.A.". 11% of reviews in this sample
    contain such patterns, and the authors of these six books are
    J.R.R. Tolkien, C.S. Lewis and G.R.R. Martin -- precisely the names
    `ner.py` is meant to extract. Masking them keeps contraction expansion
    (which 66% of reviews need) without damaging the entity text.
    """
    found: list[str] = []

    def _mask(match: re.Match) -> str:
        found.append(match.group(0))
        return _ACRONYM_PLACEHOLDER.format(len(found) - 1)

    return _ACRONYM.sub(_mask, text), found


def _restore_acronyms(text: str, found: list[str]) -> str:
    """Put the original acronyms back after contraction expansion."""
    for i, original in enumerate(found):
        text = text.replace(_ACRONYM_PLACEHOLDER.format(i), original)
    return text


def clean_text(text: str) -> str:
    """
    Apply the study guide's cleaning steps to a single review.

    Order matters and is deliberate:

    1. Unescape HTML entities -- twice, because this scrape contains
       double-escaped values ("&amp;quot;" -> "&quot;" -> '"'). Must run
       before tag stripping so that an escaped "&lt;br&gt;" becomes a real
       tag and is then removed.
    2. Strip HTML tags. Measured at 0% in the current 6-title sample, but
       kept because the guide names it and the pipeline is meant to accept
       reviews from other sources. A regex is used rather than BeautifulSoup
       purely for speed at zero expected matches.
    3. Remove URLs and emails.
    4. Expand contractions ("don't" -> "do not"), affecting 66% of reviews,
       with dotted acronyms masked first (see `_protect_acronyms`). Run
       before boundary repair so the apostrophe forms are already gone.
    5. Repair missing sentence boundaries -- see `_MISSING_SENTENCE_SPACE`.
       This is the step that makes sentence splitting trustworthy.
    6. Collapse runs of whitespace.

    Note what is deliberately *not* done here: no lowercasing, no stopword
    removal, no punctuation stripping. Those belong to `normalize()` and
    would damage the transformer/NER track.
    """
    import contractions

    if not isinstance(text, str):
        return ""

    text = html.unescape(html.unescape(text))
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text, acronyms = _protect_acronyms(text)
    text = contractions.fix(text)
    text = _restore_acronyms(text, acronyms)
    text = _MISSING_SENTENCE_SPACE.sub(r"\1 \2", text)
    text = _WHITESPACE.sub(" ", text)

    return text.strip()


def count_boundary_defects(texts: pd.Series) -> int:
    """
    Count reviews with at least one missing sentence boundary.

    Exposed as its own function because the before/after delta is worth
    reporting: it quantifies how much of the aspect-tagging stage would
    have been corrupted by mis-split sentences.
    """
    return int(texts.astype(str).str.contains(_MISSING_SENTENCE_SPACE_TEST, regex=True).sum())


# --------------------------------------------------------------------------
# Step 2b -- Sentence Splitting
# --------------------------------------------------------------------------


def split_sentences(df: pd.DataFrame, text_col: str = "review_text_clean") -> pd.DataFrame:
    """
    Explode cleaned reviews into one row per sentence.

    Produces the table the rule-based aspect tagger consumes:
    `title_id, review_id, sentence_id, sentence_text`. `sentence_id` is
    the 0-based position of the sentence within its review, so a sentence
    is uniquely identified by (review_id, sentence_id).

    Run this on `review_text_clean`, never on the raw column -- see the
    module docstring for why.
    """
    nlp = _get_sentencizer()
    texts = df[text_col].fillna("").astype(str).tolist()

    rows = []
    for (_, review), doc in zip(df.iterrows(), nlp.pipe(texts, batch_size=200)):
        for i, sent in enumerate(doc.sents):
            sentence = sent.text.strip()
            if sentence:
                rows.append(
                    {
                        "title_id": review["title_id"],
                        "review_id": review["review_id"],
                        "sentence_id": i,
                        "sentence_text": sentence,
                    }
                )

    return pd.DataFrame(rows, columns=["title_id", "review_id", "sentence_id", "sentence_text"])


# --------------------------------------------------------------------------
# Steps 2c/2d -- Tokenization and Normalization
# --------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """
    Word-level tokenization (the guide's first tokenizer type).

    Word-based rather than subword because this feeds the Bag-of-Words /
    TF-IDF track, where features must stay human-readable -- a top-terms
    table showing "hogwarts" is interpretable in a way that "hog" + "##warts"
    is not. The transformer track does its own subword tokenization
    internally and never calls this.
    """
    return [token.text for token in _get_lemmatizer().tokenizer(str(text))]


def normalize(text: str, use_stemmer: bool = False) -> str:
    """
    Apply the guide's normalization steps: lowercase, remove stopwords,
    then lemmatize (or stem).

    Lemmatization is the default rather than stemming on the guide's own
    argument: a lemma is always a real dictionary word, whereas a stem may
    not be -- its cited failure case is 'happy' -> 'happi'. `use_stemmer`
    is kept so the two can be shown side by side in the slides.

    Punctuation and non-alphabetic tokens are dropped here (not in
    `clean_text`) because they are noise as TF-IDF features but are needed
    by the sentence splitter that runs before this.
    """
    stop = _get_stopwords()

    if use_stemmer:
        stemmer = _get_stemmer()
        tokens = [t.lower() for t in tokenize(text) if t.isalpha()]
        return " ".join(stemmer.stem(t) for t in tokens if t not in stop)

    doc = _get_lemmatizer()(str(text))
    return " ".join(
        token.lemma_.lower()
        for token in doc
        if token.is_alpha and token.lemma_.lower() not in stop
    )


def normalize_series(texts: pd.Series, use_stemmer: bool = False) -> pd.Series:
    """
    Batched `normalize()` over a column.

    Uses `nlp.pipe` rather than calling `normalize()` per row: spaCy's
    per-call overhead dominates at 9k documents, and batching cuts this
    step from minutes to seconds.
    """
    if use_stemmer:
        return texts.map(lambda t: normalize(t, use_stemmer=True))

    nlp = _get_lemmatizer()
    stop = _get_stopwords()
    out = [
        " ".join(
            token.lemma_.lower()
            for token in doc
            if token.is_alpha and token.lemma_.lower() not in stop
        )
        for doc in nlp.pipe(texts.fillna("").astype(str).tolist(), batch_size=200)
    ]
    return pd.Series(out, index=texts.index)


# --------------------------------------------------------------------------
# Pipeline entry point
# --------------------------------------------------------------------------


def process_reviews(df: pd.DataFrame, text_col: str = "review_text") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full Stage 2 chain over a reviews DataFrame.

    Returns `(reviews, sentences)` where `reviews` gains the two text
    columns described in the module docstring and `sentences` is the
    per-sentence table for aspect tagging.

    Prints the boundary-defect count before and after cleaning, since that
    delta is the clearest evidence this stage was necessary.
    """
    df = df.copy()

    before = count_boundary_defects(df[text_col])
    df["review_text_clean"] = df[text_col].map(clean_text)
    after = count_boundary_defects(df["review_text_clean"])
    print(f"  sentence-boundary defects repaired: {before} -> {after} ({before / len(df):.1%} of reviews affected)")

    df["review_text_normalized"] = normalize_series(df["review_text_clean"])

    sentences = split_sentences(df)
    print(f"  sentences extracted: {len(sentences):,} from {len(df):,} reviews")

    return df, sentences


if __name__ == "__main__":
    processed_dir = Path("data/processed")
    reviews = pd.read_csv(processed_dir / "reviews_selected.csv")

    print(f"Stage 2 -- Text Processing over {len(reviews):,} reviews")
    reviews, sentences = process_reviews(reviews)

    reviews.to_csv(processed_dir / "reviews_selected.csv", index=False)
    sentences.to_csv(processed_dir / "sentences.csv", index=False)
    print(f"  wrote {processed_dir / 'reviews_selected.csv'} and {processed_dir / 'sentences.csv'}")
