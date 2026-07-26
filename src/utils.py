"""
utils.py
========
Shared helper functions used across the pipeline (e.g. I/O helpers,
text normalisation, path constants).

Domain-specific stopwording
----------------------------
representation.py (TF-IDF), keyword_extraction.py (KeyBERT) and ner.py
(entity mentions) all hit the same failure mode: standard English
stopword lists (nltk, sklearn's "english") only remove generic function
words (the, a, is) -- they have no way to know that, for a project
comparing six specific books, "harry"/"potter"/"rowling" for one title
and "book"/"read"/"reading"/"series" for all six are exactly as
uninformative as "the" is in general. A review saying "Harry Potter" is
not a finding about that book, since every review of it will say so --
the equivalent, book-specific case of the Text Processing lecture's own
worked example, where Gerard Salton's own surname kept topping a
term-frequency ranking until a second, corpus-specific stopword pass was
applied on top of the generic list.

This module is that second pass, shared by all three consumers so the
rule (and its exceptions) live in exactly one place.
"""

import ast
import re

# Generic book-review vocabulary that is near-universal across reviews of
# ANY book, so it carries no signal about what makes THIS book's reviews
# distinctive. Deliberately conservative -- praise/complaint adjectives
# that could plausibly be genre- or book-specific ("thrilling", "boring")
# are left alone; this list is restricted to words about the act of
# reading/reviewing itself, not the book's content.
REVIEW_BOILERPLATE_STOPWORDS = {
    "book", "books", "novel", "novels", "story", "stories", "read", "reads", "reading",
    "reader", "readers", "series", "page", "pages", "chapter", "chapters",
    "author", "authors", "one", "good", "great", "really", "would", "could",
    "get", "got", "much", "also", "even", "first", "time", "well", "like",
    "love", "loved", "loves",
    # Retail/platform/format vocabulary -- as edition- and retailer-confounded
    # as the price/physical-quality aspects the team decided not to surface
    # in the app at all (reviews span many editions/formats/sellers, so this
    # tells a bookshop nothing about the book itself). "kindle" in particular
    # was showing up as a top "theme" for several titles before this was added.
    "stars", "star", "review", "reviews", "reviewer", "reviewed", "bought", "buy",
    "buying", "purchase", "purchased", "purchasing", "kindle", "amazon", "hardcover",
    "paperback", "edition", "copy", "copies", "ebook",
    # Generic conversational filler that survived n-gram candidate
    # generation (not standard stopwords, so sklearn's own "english" list
    # doesn't catch them) but carries no book-specific meaning -- found by
    # inspecting the real KeyBERT output after the trigram+MMR change.
    "just", "wait", "know", "did", "going", "way", "lot", "thing", "things",
    # Common nouns spaCy's NER mistags as a named entity (capitalized
    # mid-sentence, or simply a frequent thematic word) -- generic across
    # any fantasy-genre book's reviews, not specific to one title. Found
    # by inspecting real NER output ("Wizardry" surfaced as a 133-mention
    # "entity" in one title's cast-and-places list; it names no one).
    "wizardry",
}


def title_author_stopwords(title: str, authors, publisher: str | None = None) -> set[str]:
    """
    Tokenize a single book's own title, author name(s), and (optionally)
    publisher into a lowercase word set, for excluding self-referential
    terms ("harry", "potter", "rowling", "bloomsbury") from that book's
    keyword/entity outputs.

    `authors` may already be a list, or the stringified-list form found
    in reviews_selected.csv (e.g. "['George R. R. Martin']", per the
    README's documented convention) -- both are accepted. `publisher` is
    optional (some titles have none recorded, and older callers that
    built this from a frame without a publisher column pass nothing) --
    a publisher name distorting a topic list ("Bloomsbury", "Bantam") is
    exactly the same class of noise as the book's own title/author.
    """
    if isinstance(authors, str):
        try:
            authors = ast.literal_eval(authors)
        except (ValueError, SyntaxError):
            authors = [authors]
    elif not isinstance(authors, list):
        authors = []

    text = f"{title} {' '.join(str(a) for a in authors)}"
    if isinstance(publisher, str) and publisher.strip():
        text += f" {publisher}"
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", text)}

    # Add naive singular/plural variants both ways. representation.py's
    # TF-IDF vocabulary comes from LEMMATIZED text (text_processing.py),
    # so "The Lord of the Rings" -> raw token "rings", but the term that
    # actually needs excluding is the lemma "ring"; "A Feast for Crows"
    # has the same mismatch ("crows" vs. lemma "crow"). A blunt "strip/add
    # trailing s" pass catches the regular-plural case without adding a
    # second lemmatizer dependency just for this -- it will not catch
    # irregular plurals, but none of this project's six titles have one.
    variants = set()
    for w in words:
        if w.endswith("s") and len(w) > 3:
            variants.add(w[:-1])
        else:
            variants.add(w + "s")
    return words | variants


def build_title_author_stopwords(reviews) -> dict:
    """
    Bulk version of `title_author_stopwords`: one row per `title_id` ->
    that title's exclude set. `reviews` needs `title_id`, `title`,
    `authors` columns (duplicates per title_id are fine and expected --
    reviews_selected.csv has one row per review, not per title).
    `publisher` is included too when present in `reviews` -- callers
    without it (e.g. representation.py's per-book documents frame) still
    work unchanged, just without publisher-name exclusion.
    """
    cols = ["title_id", "title", "authors"]
    has_publisher = "publisher" in reviews.columns
    if has_publisher:
        cols.append("publisher")
    unique = reviews.drop_duplicates("title_id")[cols]
    return {
        row.title_id: title_author_stopwords(
            row.title, row.authors, row.publisher if has_publisher else None
        )
        for row in unique.itertuples(index=False)
    }


def term_is_excluded(term: str, exclude_words: set[str]) -> bool:
    """
    True if ANY constituent word of `term` (a unigram or bigram) is in
    `exclude_words` -- so a bigram like "harry potter" or "read book" is
    dropped whenever either of its words is self-referential or generic
    boilerplate, not only when the whole phrase matches exactly.
    """
    return any(word in exclude_words for word in term.lower().split())
