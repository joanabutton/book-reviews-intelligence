"""
streamlit_app.py
================
Book Reviews Intelligence — the prototype dashboard (the brief's required
deliverable), styled as an indie bookshop's reading room: parchment,
serif type, warm inks. A compact per-book header (title, KPIs, stocking
verdict, review-lens filter) stays visible above four navigable views
(Overview / Reader language / Review voices / Model quality), so the
business decision, the explanatory narrative and the technical evidence
sit at three distinct visual levels instead of one long scroll.

Design note: the palette here is chosen for a warm literary atmosphere
rather than for maximal colourblind separation — a deliberate branding
choice. Sentiment uses olive (approval) vs terracotta (reservation);
everything else is sepia/walnut on parchment.

Navigation is a plain Python if/elif branch driven by a single
st.radio(horizontal=True), not st.tabs() -- Streamlit executes every
st.tabs() body on every rerun regardless of which tab is visible, which
would defeat the point of a "compact, navigable" page for anything this
size. Only the selected view's branch runs.

Reads only the processed CSVs in data/processed/ — it runs no models, so
it starts instantly and works offline.

Run with:
    streamlit run app/streamlit_app.py
"""

import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"
sys.path.insert(0, str(REPO / "src"))

# calculate_stock_verdict / verdict_factor_rows are pure, deterministic
# functions (no model, no API) -- safe and cheap to call on every rerun.
# build_book_context / build_fallback_brief are only used in the fallback
# path (a title with no pre-generated row in staff_pick_reports.csv),
# reusing the exact same logic llm_report.py's own batch generation uses,
# rather than duplicating it.
from llm_report import (
    CONTENT_ASPECTS,
    MIN_ASPECT_SUPPORT,
    build_book_context,
    build_fallback_brief,
    calculate_stock_verdict,
    verdict_factor_rows,
)
from utils import REVIEW_BOILERPLATE_STOPWORDS, build_title_author_stopwords, term_is_excluded

# Verdicts that map to the existing "good" (olive/approval) card colour;
# everything else uses the existing default (terracotta/reservation)
# colour -- reusing the two colours already in the visual design rather
# than inventing a third for the two new middle verdicts.
POSITIVE_VERDICTS = {"Feature prominently", "Stock confidently"}

# --- Palette: warm, literary, architectural -------------------------------
PARCHMENT = "#efe6d2"   # page
CARD = "#f7f0dc"        # lighter cream card
INK = "#2e2013"         # near-black walnut (headings)
BODY = "#4a3826"        # walnut (body text)
MUTED = "#7a6a52"       # taupe (secondary)
RULE = "#c9b896"        # aged-paper edge
LEATHER = "#8a5a2b"     # spine
GILT = "#a9852f"        # gilt lettering
APPROVAL = "#6e7b4e"    # olive — positive sentiment
RESERVE = "#a2472b"     # terracotta — negative sentiment
BROWNS = ["#5c4033", "#6f4e37", "#8a5a2b", "#7b3f00", "#a0522d", "#933d1e", "#4a3826", "#8b5e3c"]

# Literary aspects only -- value_price and physical_quality are excluded
# from this app entirely, not just hidden: reviews are aggregated across
# many different physical editions with no per-edition breakdown, so a
# price/binding complaint is evidence about one specific printing, not
# the book as a literary work, and a bookshop sets its own price
# regardless of what a reviewer paid elsewhere. Reuses CONTENT_ASPECTS
# from llm_report.py rather than a second hardcoded list, so the brief
# and this chart can never disagree about which aspects exist.
ASPECT_ORDER = CONTENT_ASPECTS
ASPECT_LABEL = {
    "plot": "Plot", "characters": "Characters",
    "writing_style": "Writing style", "pacing": "Pacing",
}
LABELS = ["negative", "neutral", "positive"]

NAV_VIEWS = ["Overview", "Reader language", "Review voices", "Model quality"]

# A warm serif TTF for the word clouds (server-side render). Probe a few
# common ones; fall back to WordCloud's default if none are present (e.g. on
# a Linux deploy host — see requirements note about bundling a font later).
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/BOOKOS.TTF", "C:/Windows/Fonts/Constantia.ttf",
    "C:/Windows/Fonts/Georgia.ttf", "C:/Windows/Fonts/Cambria.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]
FONT_PATH = next((p for p in _FONT_CANDIDATES if Path(p).exists()), None)


# --- Data -----------------------------------------------------------------
@st.cache_data
def load_data() -> dict:
    """
    Loads every processed table the dashboard needs, ONCE per distinct
    set of underlying files -- @st.cache_data means this whole function
    (including the staff_pick_reports.csv read, the only OpenAI-derived
    data here) does not re-run on every widget interaction/rerun; it only
    re-runs if the files on disk change or the cache is explicitly
    cleared. The OpenAI API itself is never called from this app -- only
    from src/llm_report.py's own offline batch script -- so there is no
    live API cost to cache against in the first place, only the cost of
    re-reading CSVs, which this decorator already avoids.
    """
    read = lambda name: pd.read_csv(PROCESSED / name)
    data = {
        "stats": read("book_stats.csv"),
        "sentiment": read("sentiment_scores.csv"),
        "entities": read("entities_top_by_title.csv"),
        # Raw per-mention entities (has review_id) -- needed to re-aggregate
        # a filtered view; entities_top_by_title.csv above is already
        # collapsed to the whole-book top 10 and can't be sliced by review.
        "entities_raw": read("entities.csv"),
        "keybert": read("keywords_by_book.csv"),
        "tfidf": read("tfidf_top_terms.csv"),
        # Per-review keyword candidates (not just the per-book ranking) --
        # needed so the star-rating filter can re-aggregate KeyBERT's
        # output for a subset of reviews without a new model call (see
        # filtered_keybert_terms below).
        "keywords_per_review": read("keywords.csv"),
        # Per-sentence aspect tags, for the per-aspect quotation tabs.
        "sentence_aspects": read("sentence_aspects.csv"),
    }
    rp = PROCESSED / "staff_pick_reports.csv"
    data["reports"] = pd.read_csv(rp) if rp.exists() else None
    data["reviews"] = pd.read_csv(
        PROCESSED / "reviews_selected.csv",
        usecols=["review_id", "title_id", "rating", "review_text_clean", "review_text_normalized"],
    )
    # title/authors/publisher/categories per title_id -- used for the
    # fallback-brief path (build_book_context) and for building each
    # book's title/author/publisher exclude set for the filtered TF-IDF
    # and KeyBERT views (utils.build_title_author_stopwords).
    data["book_meta"] = pd.read_csv(
        PROCESSED / "reviews_selected.csv",
        usecols=["title_id", "title", "authors", "publisher", "categories"],
    ).drop_duplicates("title_id")
    return data


def net_sentiment(labels: pd.Series) -> int:
    if labels.empty:
        return 0
    return round(100 * ((labels == "positive").mean() - (labels == "negative").mean()))


def aspect_table(sentiment: pd.DataFrame, title_id: str) -> pd.DataFrame:
    book = sentiment[sentiment.title_id == title_id]
    rows = []
    for aspect in ASPECT_ORDER:
        labels = book.loc[book.aspect == aspect, "sentiment_label"]
        rows.append({"aspect": ASPECT_LABEL[aspect], "net": net_sentiment(labels), "mentions": int(len(labels))})
    return pd.DataFrame(rows)


def negative_content_aspect_count(sentiment: pd.DataFrame, title_id: str) -> int:
    """
    How many of the tracked LITERARY aspects (not edition/price -- see
    CONTENT_ASPECTS in llm_report.py) score net-negative with enough
    tagged sentences to trust (MIN_ASPECT_SUPPORT), for this book. The
    one input to calculate_stock_verdict() the dashboard has to derive
    itself rather than read directly off book_stats.csv.
    """
    book = sentiment[sentiment.title_id == title_id]
    count = 0
    for aspect in CONTENT_ASPECTS:
        labels = book.loc[book.aspect == aspect, "sentiment_label"]
        if len(labels) >= MIN_ASPECT_SUPPORT and net_sentiment(labels) < 0:
            count += 1
    return count


STAR_BUCKETS = ["All reviews", "1-2 stars", "3 stars", "4-5 stars"]


def bucket_mask(reviews: pd.DataFrame, bucket: str) -> pd.Series:
    """Boolean mask over `reviews` for the selected star-rating bucket."""
    if bucket == "1-2 stars":
        return reviews["rating"] <= 2
    if bucket == "3 stars":
        return reviews["rating"] == 3
    if bucket == "4-5 stars":
        return reviews["rating"] >= 4
    return pd.Series(True, index=reviews.index)  # "All reviews"


@st.cache_data
def filtered_aspect_table(sentiment: pd.DataFrame, review_ids: frozenset, title_id: str) -> pd.DataFrame:
    """
    Aspect sentiment restricted to a subset of review_ids (the active
    star-rating bucket for this book). Cached on (title_id, review_ids)
    -- review_ids is a frozenset so it hashes, letting Streamlit skip
    recomputation when the same book+bucket combination recurs.
    """
    book = sentiment[(sentiment.title_id == title_id) & (sentiment.review_id.isin(review_ids))]
    rows = []
    for aspect in CONTENT_ASPECTS:
        labels = book.loc[book.aspect == aspect, "sentiment_label"]
        rows.append({"aspect": ASPECT_LABEL[aspect], "net": net_sentiment(labels), "mentions": int(len(labels))})
    return pd.DataFrame(rows)


@st.cache_data
def filtered_keybert_terms(keywords_per_review: pd.DataFrame, review_ids: frozenset,
                           title_id: str, title_author_map: dict, top_n: int = 10) -> pd.DataFrame:
    """
    Re-aggregate KeyBERT's per-review output for a filtered subset of
    reviews -- no model call needed, since KeyBERT already scored every
    review once (keywords.csv); filtering only changes which rows go
    into rank_keywords()'s frequency/word-count/score ranking. This is
    exactly why keywords.csv (the per-review table) is loaded alongside
    keywords_by_book.csv -- the whole-book ranking can't be sliced after
    the fact, but the per-review candidates can be re-aggregated for any
    subset cheaply.
    """
    from keyword_extraction import rank_keywords

    subset = keywords_per_review[
        (keywords_per_review.title_id == title_id) & (keywords_per_review.review_id.isin(review_ids))
    ]
    if subset.empty:
        return pd.DataFrame(columns=["title_id", "term", "score", "rank"])
    return rank_keywords(subset, top_n=top_n, title_author_map=title_author_map)


@st.cache_data
def filtered_tfidf_terms(reviews: pd.DataFrame, review_ids: frozenset, title_id: str,
                         title_author_map: dict, top_n: int = 10) -> pd.DataFrame:
    """
    Live TF-IDF refit restricted to the active star-rating bucket --
    across ALL SIX books, not just the one being displayed. TF-IDF's IDF
    weighting only means anything when comparing multiple documents;
    refitting on a single book's filtered subset alone would degenerate
    to plain term frequency, losing exactly the "distinctive to this
    book" signal that makes TF-IDF worth showing. Cheap (sklearn, no
    model) even refit on every filter change; cached per (bucket,
    title_id) so re-selecting the same book+bucket skips recomputing.

    Reviews with no text in this bucket (e.g. a book with zero 1-2-star
    reviews) get an empty document, which TfidfVectorizer handles as an
    all-zero row rather than an error.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    from representation import MIN_DF, NGRAM_RANGE

    subset = reviews[reviews.review_id.isin(review_ids)]
    docs = (
        subset.groupby("title_id")["review_text_normalized"]
        .apply(lambda s: " ".join(s.fillna("").astype(str)))
        .reindex(reviews["title_id"].unique(), fill_value="")
    )
    if docs.eq("").all():
        return pd.DataFrame(columns=["title_id", "term", "score", "rank"])

    vectorizer = TfidfVectorizer(ngram_range=NGRAM_RANGE, min_df=1)
    matrix = vectorizer.fit_transform(docs)
    terms = vectorizer.get_feature_names_out()

    if title_id not in docs.index:
        return pd.DataFrame(columns=["title_id", "term", "score", "rank"])
    row_idx = docs.index.get_loc(title_id)
    dense = matrix[row_idx].toarray().ravel()
    exclude = REVIEW_BOILERPLATE_STOPWORDS | title_author_map.get(title_id, set())

    rows, rank = [], 0
    for idx in dense.argsort()[::-1]:
        if dense[idx] <= 0:
            break
        term = terms[idx]
        if term_is_excluded(term, exclude):
            continue
        rank += 1
        rows.append({"title_id": title_id, "term": term, "score": float(dense[idx]), "rank": rank})
        if rank >= top_n:
            break
    return pd.DataFrame(rows)


@st.cache_data
def filtered_entities(entities_raw: pd.DataFrame, review_ids: frozenset, title_id: str,
                      title_author_map: dict, top_n: int = 10) -> pd.DataFrame:
    """
    Re-aggregate NER's per-mention output for a filtered subset of
    reviews -- no spaCy call needed, entities.csv already has every
    mention; filtering only changes which rows go into
    ner.top_entities_by_title()'s normalization/count/rank logic.
    """
    from ner import top_entities_by_title

    subset = entities_raw[(entities_raw.title_id == title_id) & (entities_raw.review_id.isin(review_ids))]
    if subset.empty:
        return pd.DataFrame(columns=["title_id", "mention_count", "entity_text", "entity_type", "type_group"])
    return top_entities_by_title(subset, top_n=top_n, title_author_map=title_author_map)


@st.cache_data
def wordcloud_png(freqs: dict, width: int = 640, height: int = 260, seed: int = 7):
    def brown(word, font_size, position, orientation, random_state=None, **kw):
        return BROWNS[(hash(word) + font_size) % len(BROWNS)]

    wc = WordCloud(
        width=width, height=height, background_color=PARCHMENT, font_path=FONT_PATH,
        color_func=brown, prefer_horizontal=0.92, relative_scaling=0.4, margin=6,
        random_state=seed, max_words=len(freqs) or 1,
    )
    return wc.generate_from_frequencies(freqs).to_array()


# --- Charts ---------------------------------------------------------------
def sentiment_chart(df: pd.DataFrame):
    """
    Only plots aspects with >= MIN_ASPECT_SUPPORT tagged sentences -- the
    SAME evidence floor build_book_context() uses to decide what belongs
    in the bookseller's brief. Before this filter, a low-mention aspect
    (e.g. Wizard of Oz's pacing, tagged in only 5 sentences) could show a
    large net score here purely from a handful of ambiguous sentences,
    while the brief correctly omitted it as too little evidence to trust
    -- the chart and the brief would then visibly contradict each other
    for the same book. Matching the floor means a book can show fewer
    than six bars; that is the correct, honest behaviour, not a bug --
    see the caption below the chart.

    Each bar ends with its own signed value (e.g. "+52") so the number
    doesn't require hovering a tooltip to read.
    """
    df = df[df.mentions >= MIN_ASPECT_SUPPORT].copy()
    df["mood"] = df["net"].apply(lambda v: "approval" if v >= 0 else "reservation")
    df["label"] = df["net"].map("{:+d}".format)
    y_enc = alt.Y("aspect:N", sort=[ASPECT_LABEL[a] for a in ASPECT_ORDER], title=None,
                  axis=alt.Axis(labelFont="Georgia, serif", labelColor=BODY, labelFontSize=15))
    base = alt.Chart(df).encode(y=y_enc)
    bars = base.mark_bar(size=24, cornerRadius=3).encode(
        x=alt.X("net:Q", title="reservation  ·  approval", scale=alt.Scale(domain=[-100, 100]),
                axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif",
                              labelColor=MUTED, titleColor=MUTED, grid=False)),
        color=alt.Color("mood:N", scale=alt.Scale(domain=["approval", "reservation"], range=[APPROVAL, RESERVE]), legend=None),
        tooltip=[alt.Tooltip("aspect:N", title="Aspect"), alt.Tooltip("net:Q", title="Net sentiment"),
                 alt.Tooltip("mentions:Q", title="Mentions", format=",")],
    )
    # Split into two static-alignment layers (rather than one conditional
    # layer) -- align/dx are mark properties in this Altair version, which
    # only accept a plain constant, not a per-datum condition/field.
    pos, neg = df[df.net >= 0], df[df.net < 0]
    label_pos = alt.Chart(pos).mark_text(
        font="Georgia, serif", fontSize=13, color=INK, align="left", dx=8,
    ).encode(y=y_enc, x="net:Q", text="label:N")
    label_neg = alt.Chart(neg).mark_text(
        font="Georgia, serif", fontSize=13, color=INK, align="right", dx=-8,
    ).encode(y=y_enc, x="net:Q", text="label:N")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=RULE, strokeWidth=1.5).encode(x="x:Q")
    return (zero + bars + label_pos + label_neg).properties(
        height=58 * len(df), background=PARCHMENT
    ).configure_view(strokeWidth=0)


def keybert_rank_chart(df: pd.DataFrame):
    """
    Ranked horizontal bar chart of the top KeyBERT phrases -- the
    analytical counterpart to the decorative word cloud shown above it in
    the Reader language view, so a reader can tell "pretty illustration"
    apart from "ranked evidence" at a glance rather than the two looking
    like the same kind of chart.
    """
    df = df.sort_values("rank").head(8).copy()
    df["label"] = df["score"].map("{:.2f}".format)
    order = df.sort_values("rank", ascending=False)["term"].tolist()
    bars = alt.Chart(df).mark_bar(color=LEATHER, cornerRadius=2).encode(
        y=alt.Y("term:N", sort=order, title=None,
                scale=alt.Scale(paddingInner=0.35, paddingOuter=0.2),
                axis=alt.Axis(labelFont="Georgia, serif", labelColor=BODY, labelFontSize=13,
                              labelOverlap=False, labelLimit=260)),
        x=alt.X("score:Q", title="Relevance",
                axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=MUTED, titleColor=MUTED, grid=False)),
        tooltip=[alt.Tooltip("term:N", title="Phrase"), alt.Tooltip("score:Q", title="Relevance", format=".3f")],
    )
    text = bars.mark_text(align="left", dx=5, font="Georgia, serif", fontSize=11, color=MUTED).encode(text="label:N")
    return (bars + text).properties(height=max(170, 34 * len(df)), background=PARCHMENT).configure_view(strokeWidth=0)


def rating_chart(ratings: pd.Series):
    """
    Star counts, ordered 1-5, with a count+% label on each bar.

    This dataset's ratings are heavily skewed (a typical title is ~80%
    five-star), so the 1-3 star bars can be a few pixels tall next to a
    five-star bar filling the chart -- labels placed directly above each
    bar's own (tiny) height would collide into an unreadable cluster near
    the axis. `label_y` decouples label placement from the bar's true
    height: labels never sit lower than a small fixed fraction of the
    tallest bar, so they stay legible regardless of skew, while the bars
    themselves still encode the real values accurately.
    """
    total = len(ratings)
    counts = ratings.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).astype(int)
    df = counts.rename_axis("stars").reset_index(name="count")
    df["pct"] = df["count"] / total if total else 0
    # Two-line label (count, then %) via Vega-Lite's lineBreak, not one long
    # inline string -- five ~11-character labels ("2,952 (81%)") packed into
    # five narrow ordinal columns overlap each other horizontally at any
    # reasonable chart width; splitting into two short lines halves the
    # width each label actually needs. Built with vectorized string ops,
    # not df.apply(axis=1): apply(axis=1) silently upcasts an entire mixed-
    # dtype row (int `count` + float `pct`) to float, turning "2,952" into
    # "2,952.0" in the label -- an easy, easy-to-miss pandas gotcha.
    df["label"] = df["count"].map("{:,}".format) + "\n(" + (df["pct"] * 100).round().astype(int).astype(str) + "%)"
    floor = max(df["count"].max() * 0.11, 1)
    df["label_y"] = df["count"].clip(lower=floor)

    bars = (
        alt.Chart(df).mark_bar(color=LEATHER, cornerRadius=2, size=34)
        .encode(
            x=alt.X("stars:O", title="Stars", sort=[1, 2, 3, 4, 5],
                    axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=BODY, titleColor=MUTED)),
            y=alt.Y("count:Q", title="Reviews", axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=MUTED, titleColor=MUTED, grid=False)),
            tooltip=[alt.Tooltip("stars:O", title="Stars"), alt.Tooltip("count:Q", title="Reviews", format=","),
                     alt.Tooltip("pct:Q", title="Share", format=".1%")],
        )
    )
    labels = alt.Chart(df).mark_text(
        dy=-14, lineHeight=13, font="Georgia, serif", fontSize=11, color=BODY, lineBreak="\n",
    ).encode(
        x=alt.X("stars:O", sort=[1, 2, 3, 4, 5]), y=alt.Y("label_y:Q"), text="label:N",
    )
    return (bars + labels).properties(height=210, width=320, background=PARCHMENT).configure_view(strokeWidth=0)


TYPE_GROUP_COLOR = {"People": BROWNS[0], "Places": BROWNS[2], "Works / institutions": BROWNS[4]}


def entity_bar_chart(entities: pd.DataFrame):
    """
    Grouped ranked bar chart of named entities -- replaces the NER word
    cloud with something character names read more precisely as (exact
    spelling matters for a name; a cloud's size-by-frequency layout
    doesn't), grouped by type (People / Places / Works & institutions).

    Two Vega-Lite defaults fought against this chart and had to be
    turned off explicitly:
    - A fixed pixel `height` on mark_bar doesn't guarantee a gap between
      bars -- the actual band step comes from the Y scale, and a bar
      whose own height nearly fills that step reads as one continuous
      block (a histogram) once rendered at Streamlit's container width.
      Fixed by controlling the gap directly via the band scale's
      paddingInner/paddingOuter instead of the mark's own height.
    - Vega-Lite hides axis labels it estimates would overlap by default
      (`labelOverlap` is on), which silently dropped some entity names
      rather than showing them squeezed. `labelOverlap=False` forces
      every bar's label to render; `labelLimit` stops long names like
      "Hogwarts School of Witchcraft" being truncated to "…" instead.
    """
    df = entities.copy()
    df["order"] = df["type_group"].map({"People": 0, "Places": 1, "Works / institutions": 2}).fillna(3)
    df = df.sort_values(["order", "mention_count"], ascending=[True, False])
    label_order = df["entity_text"].tolist()

    row_height = 34  # generous per-entity band height so no label ever needs hiding
    return (
        alt.Chart(df)
        .mark_bar(cornerRadius=2)
        .encode(
            y=alt.Y("entity_text:N", sort=label_order, title=None,
                    scale=alt.Scale(paddingInner=0.45, paddingOuter=0.2),
                    axis=alt.Axis(labelFont="Georgia, serif", labelColor=BODY, labelFontSize=13,
                                  labelOverlap=False, labelLimit=260)),
            x=alt.X("mention_count:Q", title="Mentions",
                    axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=MUTED, titleColor=MUTED, grid=False)),
            color=alt.Color("type_group:N", scale=alt.Scale(domain=list(TYPE_GROUP_COLOR), range=list(TYPE_GROUP_COLOR.values())),
                            legend=alt.Legend(title=None, labelFont="Georgia, serif", orient="top")),
            tooltip=[alt.Tooltip("entity_text:N", title="Entity"), alt.Tooltip("type_group:N", title="Type"),
                     alt.Tooltip("mention_count:Q", title="Mentions", format=",")],
        )
        .properties(height=max(240, row_height * len(df)), background=PARCHMENT)
        .configure_view(strokeWidth=0)
    )


def confusion_chart(matrix: pd.DataFrame):
    heat = alt.Chart(matrix).mark_rect().encode(
        x=alt.X("sentiment_label:N", title="Predicted", sort=LABELS, axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=BODY, titleColor=MUTED)),
        y=alt.Y("gold:N", title="Rating-derived label", sort=LABELS, axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=BODY, titleColor=MUTED)),
        color=alt.Color("n:Q", scale=alt.Scale(range=[CARD, LEATHER, INK]), legend=None),
        tooltip=["gold:N", "sentiment_label:N", alt.Tooltip("n:Q", format=",")],
    )
    text = heat.mark_text(baseline="middle", font="Georgia, serif", fontSize=13).encode(
        text=alt.Text("n:Q", format=","),
        color=alt.condition("datum.n > 2500", alt.value(CARD), alt.value(INK)),
    )
    return (heat + text).properties(height=230, background=PARCHMENT).configure_view(strokeWidth=0)


# --- Styling --------------------------------------------------------------
def inject_css():
    st.markdown(f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,700;1,500&family=EB+Garamond:ital@0;1&display=swap');
      .stApp {{ background: {PARCHMENT}; }}
      html, body, [class*="css"], .stMarkdown, p, li, label {{
        font-family: 'EB Garamond', Georgia, serif !important; color: {BODY};
        font-size: 1.02rem; line-height: 1.55;
      }}

      /* Hide Streamlit's default top toolbar (Deploy/Settings) -- it
         reserves a blank strip above the masthead that this app never
         uses; removing it entirely reclaims that space rather than just
         shrinking the gap next to it. The sidebar's own collapse arrow
         lives outside this element, so collapsing the sidebar still works.
         Verified against the installed package's own frontend bundle --
         this Streamlit version's real testid is stAppHeader, not the
         stHeader/stAppViewBlockContainer names an earlier pass guessed,
         which matched nothing and silently did nothing. */
      [data-testid="stAppHeader"] {{ display:none; }}

      /* Tighter vertical rhythm throughout -- Streamlit's default ~1rem
         gap between every element in the header (masthead, title, KPIs,
         verdict, filter, nav) adds up to several empty rows before any
         real content appears. */
      [data-testid="stMainBlockContainer"] {{ padding-top: 1.5rem !important; }}
      div[data-testid="stVerticalBlock"] {{ gap: 0.5rem; }}
      h1, h2, h3, h4 {{ font-family: 'Playfair Display', Georgia, serif !important; color: {INK} !important; font-weight: 700; }}
      h1 {{ font-size: 1.9rem !important; letter-spacing: .3px; }}
      [data-testid="stSidebar"] {{ background: #e8dcc2; border-right: 1px solid {RULE}; }}
      [data-testid="stSidebar"] * {{ color: {BODY}; }}
      /* The sidebar packs 3 button groups (title/section/star rating) --
         tighter rhythm than the main content so all of it fits without
         scrolling. stSidebarUserContent is Streamlit's real top-level
         sidebar content wrapper (confirmed against the installed
         package's own frontend bundle) -- reducing its padding moves
         "The Reading Room" up, rather than guessing at the generic
         block container. gap/margin below stay moderate on purpose:
         pushing them much tighter than this made heading text visually
         overlap the block above it, since there wasn't enough clearance
         left for the heading's own line-height. */
      [data-testid="stSidebarUserContent"] {{ padding-top: 0.2rem !important; }}
      /* stSidebarHeader is the small strip holding the collapse arrow --
         reduced, not hidden, so the arrow stays visible/clickable but
         doesn't reserve more height than the icon itself needs. */
      [data-testid="stSidebarHeader"] {{ padding:.25rem 0 !important; min-height:0 !important; }}
      [data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{ gap: 0.45rem; }}
      [data-testid="stSidebar"] hr {{ margin: .4rem 0; }}

      /* Masthead -- shown once, kept small so it doesn't eat the viewport */
      .masthead {{ text-align:center; border-top:2px double {LEATHER}; border-bottom:2px double {LEATHER};
        padding:.4rem 0 .55rem; margin-bottom:.8rem; }}
      .masthead .sub {{ font-family:'EB Garamond',serif; font-style:italic; color:{MUTED}; font-size:.92rem; }}

      /* Per-book compact header */
      .book-title {{ font-family:'Playfair Display',serif; color:{INK}; font-size:1.55rem;
        font-weight:700; margin:.1rem 0 .5rem; }}

      /* Roman-numeral editorial section header, reused inside every view */
      .chapter {{ font-family:'Playfair Display',serif; color:{LEATHER}; font-size:1.28rem; margin:1.1rem 0 .3rem;
        border-bottom:1px solid {RULE}; padding-bottom:.2rem; }}
      .chapter .n {{ color:{GILT}; font-style:italic; margin-right:.5rem; }}

      /* Editorial card -- the brief, TF-IDF/KeyBERT comparison cards */
      .editorial-card {{ background:{CARD}; border:1px solid {RULE}; border-left:4px solid {LEATHER};
        padding:.9rem 1.2rem; border-radius:3px; box-shadow:2px 3px 8px rgba(90,60,30,.07); margin-bottom:.6rem; }}
      .editorial-card .label {{ font-family:'Playfair Display',serif; color:{LEATHER}; font-size:.82rem;
        text-transform:uppercase; letter-spacing:.6px; font-weight:700; font-style:normal; margin:0 0 .3rem; }}
      .editorial-card p {{ font-size:.98rem !important; font-weight:400 !important; line-height:1.5;
        margin:0 0 .55rem; max-width:70ch; }}
      .editorial-card p:last-child {{ margin-bottom:0; }}
      .brief-section {{ margin-bottom:.8rem; }}
      .brief-section:last-child {{ margin-bottom:0; }}

      /* Compact stocking-verdict card, replaces the old stamp + full ladder */
      .verdict-card {{ background:{CARD}; border:1px solid {RULE}; border-left:5px solid {RESERVE};
        padding:.65rem 1.05rem; border-radius:4px; margin:.4rem 0 .7rem; }}
      .verdict-card.good {{ border-left-color:{APPROVAL}; }}
      .verdict-card .vlabel {{ text-transform:uppercase; letter-spacing:1px; font-size:.7rem; color:{MUTED}; }}
      .verdict-card .vtext {{ font-family:'Playfair Display',serif; font-size:1.2rem; font-weight:700;
        margin:.1rem 0 .2rem; color:{RESERVE}; }}
      .verdict-card.good .vtext {{ color:{APPROVAL}; }}
      .verdict-card .vevidence {{ font-size:.85rem; color:{BODY}; }}

      /* Plain-language "why this verdict" factor table */
      .factor-table {{ width:100%; border-collapse:collapse; font-size:.92rem; margin-top:.3rem; }}
      .factor-table td {{ padding:.28rem .5rem; border-bottom:1px solid {RULE}; }}
      .factor-table td:first-child {{ color:{MUTED}; }}
      .factor-table td:last-child {{ text-align:right; font-weight:600; color:{INK}; }}

      /* Upright, muted, compact captions -- methodology/filter notes,
         used instead of long italic explanatory paragraphs throughout */
      .compact-caption {{ font-size:.86rem; color:{MUTED}; margin:.15rem 0 .6rem; font-style:normal; }}
      .compact-caption b {{ color:{LEATHER}; }}

      [data-testid="stMetricValue"] {{ font-family:'Playfair Display',serif; color:{INK}; }}
      [data-testid="stMetricLabel"] {{ color:{MUTED}; }}

      /* Quotations -- italic is reserved for these (and short subtitles) */
      blockquote, .voice {{ font-style:italic; color:{BODY}; font-size:.98rem; line-height:1.42;
        border-left:2px solid {GILT}; padding-left:.9rem; margin:.35rem 0; }}

      .empty-state {{ color:{MUTED}; font-style:italic; padding:.5rem 0; }}

      /* Sidebar's three button groups (title / section / star rating) --
         real st.button elements (see main body), not radios, so the
         active/inactive states are genuine buttons rather than CSS
         pretending a radio circle is one. All three share this styling;
         a visible border on EVERY button (not just the active one) is
         deliberate -- an invisible border on inactive items reads as
         plain text, not as "this is a button you can click". */
      .nav-heading {{ font-family:'Playfair Display',serif; color:{LEATHER}; font-size:.72rem;
        text-transform:uppercase; letter-spacing:.7px; font-weight:700; margin:1.1rem 0 .7rem; line-height:1.4; }}
      .st-key-title_bar, .st-key-nav_bar, .st-key-bucket_bar {{
        display:flex; flex-direction:column; gap:.22rem;
      }}
      .st-key-title_bar button, .st-key-nav_bar button, .st-key-bucket_bar button {{
        font-family:'Playfair Display', serif !important; font-size:.82rem !important;
        line-height:1.2 !important; justify-content:flex-start !important; text-align:left !important;
        border-radius:5px !important; padding:.25rem .55rem !important; min-height:0 !important;
        border:1px solid {RULE} !important; background:{CARD} !important; color:{BODY} !important;
        box-shadow:none !important;
      }}
      .st-key-title_bar button[kind="secondary"]:hover,
      .st-key-nav_bar button[kind="secondary"]:hover,
      .st-key-bucket_bar button[kind="secondary"]:hover {{
        border-color:{LEATHER} !important; color:{LEATHER} !important;
      }}
      .st-key-title_bar button[kind="primary"],
      .st-key-nav_bar button[kind="primary"],
      .st-key-bucket_bar button[kind="primary"] {{
        background:rgba(138,90,43,0.16) !important; color:{LEATHER} !important;
        border:1.5px solid {LEATHER} !important; font-weight:700 !important;
      }}

      /* Sub-tabs (e.g. the per-aspect quote tabs within Review voices) */
      div[data-testid="stRadio"] label {{ font-family:'EB Garamond', serif !important; }}
      .stTabs [data-baseweb="tab-list"] button p {{ font-family:'EB Garamond', serif !important; font-size:1rem; }}
      .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {{ border-bottom:3px solid {LEATHER} !important; }}
      .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] p {{ color:{INK} !important; font-weight:700 !important; }}
    </style>
    """, unsafe_allow_html=True)


def chapter(n: str, title: str):
    st.markdown(f"<div class='chapter'><span class='n'>{n}</span>{title}</div>", unsafe_allow_html=True)


def render_verdict_card(verdict_result: dict, factor_rows: list[dict]) -> str:
    """
    Compact replacement for the old stamp + full five-tier ladder: just
    the chosen verdict and one plain-language evidence line (e.g.
    "Strong rating · high evidence · low disagreement"), built from the
    same verdict_factor_rows() the "Why this verdict?" expander uses, so
    the two can never disagree with each other.
    """
    good = "good" if verdict_result["verdict"] in POSITIVE_VERDICTS else ""
    by_factor = {r["factor"]: r["value"] for r in factor_rows}
    evidence_line = (
        f"{by_factor['Rating strength']} rating · {by_factor['Review evidence'].lower()} evidence · "
        f"{by_factor['Reader disagreement'].lower()} disagreement"
    )
    return (
        f"<div class='verdict-card {good}'>"
        f"<div class='vlabel'>Stocking verdict</div>"
        f"<div class='vtext'>{verdict_result['verdict']}</div>"
        f"<div class='vevidence'>{evidence_line}</div>"
        f"</div>"
    )


def render_factor_table(factor_rows: list[dict], neg_count: int) -> str:
    """Recurring reservations is only shown when it actually applies (neg_count > 0)."""
    rows = [r for r in factor_rows if r["factor"] != "Recurring reservations" or neg_count > 0]
    body = "".join(f"<tr><td>{r['factor']}</td><td>{r['value']}</td></tr>" for r in rows)
    return f"<table class='factor-table'>{body}</table>"


SECTION_HEADERS = ["Why it may sell", "What may hold it back", "Who to hand-sell it to"]


def parse_brief_sections(body: str) -> list[tuple[str, str]]:
    """
    Split the LLM/fallback brief into its three requested labelled parts
    (see _prompt()/build_fallback_brief() in llm_report.py, which both
    produce exactly these three headers) for the stacked-subsection card
    layout. Falls back to one unlabelled section if the headers are
    missing (should not happen given the prompt/fallback contract, but
    keeps the brief renderable rather than crashing on a format the LLM
    didn't follow exactly).
    """
    clean = re.sub(r"[*#`]+", "", body)
    pattern = "|".join(re.escape(h) for h in SECTION_HEADERS)
    parts = [p.strip() for p in re.split(f"({pattern})\\s*:?", clean) if p.strip()]
    sections, i = [], 0
    while i < len(parts):
        if parts[i] in SECTION_HEADERS:
            text = parts[i + 1] if i + 1 < len(parts) else ""
            sections.append((parts[i], text))
            i += 2
        else:
            i += 1
    return sections or [("", clean.strip())]


def render_brief_card(body: str):
    sections = parse_brief_sections(body)
    parts = []
    for label, text in sections:
        paras = "".join(f"<p>{p.strip()}</p>" for p in text.split("\n") if p.strip()) or f"<p>{text.strip()}</p>"
        label_html = f"<div class='label'>{label}</div>" if label else ""
        parts.append(f"<div class='brief-section'>{label_html}{paras}</div>")
    st.markdown(f"<div class='editorial-card'>{''.join(parts)}</div>", unsafe_allow_html=True)


# --- Views ------------------------------------------------------------------
def render_overview(data: dict, title_id: str, bucket: str, subset_review_ids: frozenset,
                     verdict_result: dict, factor_rows: list[dict], neg_count: int):
    chapter("I", "The bookseller's brief")
    st.markdown(
        f"<div class='compact-caption'>Written by ChatGPT (GPT-4o-mini) from the reader-review analysis "
        "below &mdash; not a human review, and every point drawn from the numbers on this page.</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([3, 2], gap="large")
    with left:
        if data["reports"] is not None and (data["reports"].title_id == title_id).any():
            body = data["reports"].loc[data["reports"].title_id == title_id, "report"].iloc[0]
        else:
            # Deterministic fallback -- no pre-generated row for this title (a
            # new title added since llm_report.py last ran, or the API was
            # unavailable at generation time). Reuses the exact same
            # context-building logic as the offline generator.
            context = build_book_context(
                title_id, data["sentiment"], data["keybert"], data["entities"],
                data["stats"], data["book_meta"],
            )
            body = build_fallback_brief(context)
        render_brief_card(body)
    with right:
        st.markdown(f"<div class='compact-caption'>Where approval meets reservation</div>", unsafe_allow_html=True)
        aspects_here = (
            aspect_table(data["sentiment"], title_id) if bucket == "All reviews"
            else filtered_aspect_table(data["sentiment"], subset_review_ids, title_id)
        )
        if aspects_here["mentions"].ge(MIN_ASPECT_SUPPORT).any():
            st.altair_chart(sentiment_chart(aspects_here), width='stretch')
        else:
            st.markdown(
                "<div class='empty-state'>Not enough tagged sentences in this filter to show "
                "reliable aspect sentiment.</div>", unsafe_allow_html=True,
            )
        st.markdown(
            f"<div class='compact-caption'>Net sentiment ranges from &minus;100 to +100. Only aspects with "
            f"at least {MIN_ASPECT_SUPPORT} tagged sentences are shown."
            + (f" Reflects the <b>{bucket}</b> filter." if bucket != "All reviews" else "")
            + "</div>",
            unsafe_allow_html=True,
        )
        with st.expander("How aspect sentiment is calculated"):
            st.caption(
                "Each bar is net sentiment for that aspect: the % of tagged sentences read as positive "
                "('approval') minus the % read as negative ('reservation'), with zero at the vertical "
                f"line. Aspects need at least {MIN_ASPECT_SUPPORT} tagged sentences to appear here -- the "
                "same evidence floor the brief on the left uses -- so a title can show fewer than four "
                "bars, and this chart never disagrees with what the brief says about which aspects are "
                "reliable."
            )

    with st.expander("Why this verdict?"):
        st.caption(
            "A decision heuristic for a shop with limited shelf space, not an objective judgement of "
            "literary merit -- the same fixed rule applied to every title, not tuned per book."
        )
        st.markdown(render_factor_table(factor_rows, neg_count), unsafe_allow_html=True)


def render_reader_language(data: dict, title_id: str, bucket: str, subset_review_ids: frozenset,
                           title_author_map: dict):
    chapter("I", "Reader language fingerprint")
    kb = (
        data["keybert"][data["keybert"].title_id == title_id] if bucket == "All reviews"
        else filtered_keybert_terms(data["keywords_per_review"], subset_review_ids, title_id, title_author_map)
    )
    cloud_terms = kb.sort_values("rank").head(12) if len(kb) else kb
    if len(cloud_terms):
        # Rank-based weights, not raw KeyBERT scores -- a purely decorative
        # cloud where one outlier score dominates the whole layout defeats
        # the "restrained" brief; a smooth rank gradient keeps every term
        # legibly sized instead.
        n = len(cloud_terms)
        weights = {row.term: (n - i) for i, row in enumerate(cloud_terms.itertuples())}
        st.image(wordcloud_png(weights), width='stretch')
    else:
        st.markdown("<div class='empty-state'>No themes surfaced in this filter.</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='compact-caption'>A decorative view of the themes most semantically connected to "
        "this book's reviews.</div>", unsafe_allow_html=True,
    )

    chapter("II", "Ranked KeyBERT phrases")
    if bucket != "All reviews":
        st.markdown(f"<div class='compact-caption'>Reflects the <b>{bucket}</b> filter above.</div>", unsafe_allow_html=True)
    ranked = kb.sort_values("rank").head(8) if len(kb) else kb
    if len(ranked):
        st.altair_chart(keybert_rank_chart(ranked), width='stretch')
    else:
        st.markdown("<div class='empty-state'>No ranked phrases in this filter.</div>", unsafe_allow_html=True)

    chapter("III", "TF-IDF vs KeyBERT")
    st.markdown(
        "<div class='compact-caption'>TF-IDF shows which words stand out. KeyBERT shows what readers "
        "are saying about them.</div>", unsafe_allow_html=True,
    )
    if bucket == "All reviews":
        tfidf_terms = data["tfidf"][data["tfidf"].title_id == title_id].sort_values("rank").head(6)["term"].tolist()
    else:
        tfidf_terms = filtered_tfidf_terms(
            data["reviews"], subset_review_ids, title_id, title_author_map
        ).sort_values("rank").head(6)["term"].tolist()
    keybert_terms = kb.sort_values("rank").head(6)["term"].tolist() if len(kb) else []

    t1, t2 = st.columns(2, gap="large")
    with t1:
        items = "".join(f"<p>{w}</p>" for w in tfidf_terms) or "<p class='empty-state'>No distinctive terms in this filter.</p>"
        st.markdown(f"<div class='editorial-card'><div class='label'>TF-IDF / Distinctive individual vocabulary</div>{items}</div>", unsafe_allow_html=True)
    with t2:
        items = "".join(f"<p>{w}</p>" for w in keybert_terms) or "<p class='empty-state'>No themes surfaced in this filter.</p>"
        st.markdown(f"<div class='editorial-card'><div class='label'>KeyBERT / Meaningful phrases</div>{items}</div>", unsafe_allow_html=True)

    chapter("IV", "People and places readers mention")
    ent = (
        data["entities"][data["entities"].title_id == title_id] if bucket == "All reviews"
        else filtered_entities(data["entities_raw"], subset_review_ids, title_id, title_author_map)
    )
    if len(ent):
        st.altair_chart(entity_bar_chart(ent), width='stretch')
    else:
        st.markdown("<div class='empty-state'>No named entities surfaced in this filter.</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='compact-caption'>Mention count shows how often readers name something, not whether "
        "they liked it.</div>", unsafe_allow_html=True,
    )


def render_review_voices(data: dict, title_id: str, bucket: str, subset_review_ids: frozenset,
                         book_reviews: pd.DataFrame, row: pd.Series):
    chapter("I", "Voices from the reviews, by aspect")
    if bucket != "All reviews":
        st.markdown(f"<div class='compact-caption'>Reflects the <b>{bucket}</b> filter above.</div>", unsafe_allow_html=True)
    book_sentences = data["sentence_aspects"][
        (data["sentence_aspects"].title_id == title_id) & (data["sentence_aspects"].review_id.isin(subset_review_ids))
    ]
    tabs = st.tabs([ASPECT_LABEL[a] for a in CONTENT_ASPECTS])
    for aspect, tab in zip(CONTENT_ASPECTS, tabs):
        with tab:
            quotes = book_sentences.loc[book_sentences.aspect == aspect, "sentence_text"].dropna()
            quotes = quotes[quotes.str.len() > 15].drop_duplicates()
            if quotes.empty:
                st.markdown(
                    "<div class='empty-state'>No quotations tagged for this aspect in the current filter.</div>",
                    unsafe_allow_html=True,
                )
                continue
            state_key = f"voices_more::{title_id}::{bucket}::{aspect}"
            show_more = st.session_state.get(state_key, False)
            sampled = quotes.sample(min(5, len(quotes)), random_state=7).tolist()
            visible = sampled if show_more else sampled[:2]
            for txt in visible:
                snippet = txt.strip()[:220].rsplit(" ", 1)[0]
                st.markdown(f"<div class='voice'>&ldquo;{snippet}&hellip;&rdquo;</div>", unsafe_allow_html=True)
            remaining = len(sampled) - len(visible)
            if not show_more and remaining > 0:
                if st.button(f"Show {remaining} more", key=state_key + "::btn"):
                    st.session_state[state_key] = True
                    st.rerun()

    chapter("II", "How the stars fell")
    st.altair_chart(rating_chart(book_reviews["rating"]), width='stretch')
    five_star_share = (book_reviews["rating"] == 5).mean()
    st.markdown(
        f"<div class='compact-caption'><b>{five_star_share:.0%} five-star reviews</b> "
        f"({int(row.review_count):,} total). Whole-book rating distribution -- it remains fixed when "
        "the review lens changes.</div>",
        unsafe_allow_html=True,
    )


def render_model_quality(data: dict):
    from sklearn.metrics import classification_report, f1_score

    from evaluation import rating_to_label

    chapter("I", "Headline performance")
    gold = data["reviews"][["review_id", "rating"]].copy()
    gold["gold"] = gold["rating"].map(rating_to_label)
    pred = data["sentiment"][data["sentiment"].aspect == "overall"][["review_id", "sentiment_label"]]
    merged = gold.merge(pred, on="review_id", how="inner")

    maj = merged["gold"].mode()[0]
    base_f1 = f1_score(merged["gold"], [maj] * len(merged), labels=LABELS, average="macro", zero_division=0)
    model_f1 = f1_score(merged["gold"], merged["sentiment_label"], labels=LABELS, average="macro", zero_division=0)
    acc = (merged["gold"] == merged["sentiment_label"]).mean()

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{acc:.1%}")
    m2.metric("Macro-F1", f"{model_f1:.3f}", f"{model_f1 - base_f1:+.3f} vs baseline")
    m3.metric("Baseline macro-F1", f"{base_f1:.3f}")
    st.markdown(
        "<div class='compact-caption'>The dataset is strongly positive, so accuracy alone overstates "
        "performance; macro-F1 gives each class equal importance.</div>", unsafe_allow_html=True,
    )
    with st.expander("Why macro-F1 matters"):
        st.caption(
            "Rating-derived sentiment labels (4-5★ = positive, 3★ = neutral, 1-2★ = negative), not "
            f"human-annotated ground truth, are used as the reference across {len(merged):,} reviews. "
            "This shelf leans roughly 82% positive, so guessing 'positive' every time scores well on "
            "accuracy while learning nothing -- macro-F1 averages each class's F1 equally, so it can't "
            "be gamed by favouring the majority class the way accuracy can."
        )

    chapter("II", "What the model gets wrong")
    matrix = merged.groupby(["gold", "sentiment_label"]).size().reset_index(name="n")
    st.altair_chart(confusion_chart(matrix), width='stretch')
    off_diag = matrix[matrix["gold"] != matrix["sentiment_label"]]
    if len(off_diag):
        worst = off_diag.loc[off_diag["n"].idxmax()]
        st.markdown(
            f"<div class='compact-caption'>Most common confusion: reviews with a "
            f"<b>{worst.gold}</b> rating-derived label predicted as <b>{worst.sentiment_label}</b> "
            f"({int(worst.n):,} reviews).</div>", unsafe_allow_html=True,
        )
    report = classification_report(
        merged["gold"], merged["sentiment_label"], labels=LABELS, output_dict=True, zero_division=0,
    )
    class_df = pd.DataFrame(report).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]].round(3)
    st.dataframe(class_df, width='stretch')


# ===========================================================================
st.set_page_config(page_title="Book Reviews Intelligence", page_icon="📖", layout="wide")
inject_css()

try:
    data = load_data()
except FileNotFoundError as exc:
    st.error(f"Missing a processed data file: {exc}. Run the pipeline first (see README).")
    st.stop()

stats = data["stats"].sort_values("review_count", ascending=False)
# Built once per run (cheap, pure pandas) -- shared by the filtered TF-IDF,
# KeyBERT and NER re-aggregation views below, so each book's title/author/
# publisher exclude set is computed only once, not once per chart.
title_author_map = build_title_author_stopwords(data["book_meta"])

with st.sidebar:
    # All three controls below are real st.button elements, not radios --
    # Streamlit's built-in type="primary"/"secondary" attribute (themed via
    # .streamlit/config.toml's primaryColor) gives a reliably button-shaped
    # active/inactive state without depending on guessed CSS selectors into
    # Streamlit's internal radio markup, which a plain st.radio doesn't offer.
    st.markdown("<div class='nav-heading'>Choose a title</div>", unsafe_allow_html=True)
    if "title" not in st.session_state:
        st.session_state["title"] = stats.title.tolist()[0]
    with st.container(key="title_bar"):
        for t in stats.title.tolist():
            is_active = st.session_state["title"] == t
            if st.button(t, key=f"titlebtn_{t}", width="stretch",
                        type="primary" if is_active else "secondary"):
                st.session_state["title"] = t
                st.rerun()
    title = st.session_state["title"]
    title_id = stats.loc[stats.title == title, "title_id"].iloc[0]

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='nav-heading'>Choose a section</div>", unsafe_allow_html=True)
    if "nav_view" not in st.session_state:
        st.session_state["nav_view"] = NAV_VIEWS[0]
    with st.container(key="nav_bar"):
        for view in NAV_VIEWS:
            is_active = st.session_state["nav_view"] == view
            if st.button(view, key=f"navbtn_{view}", width="stretch",
                        type="primary" if is_active else "secondary"):
                st.session_state["nav_view"] = view
                st.rerun()
    nav_view = st.session_state["nav_view"]

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='nav-heading'>Choose star ratings</div>", unsafe_allow_html=True)
    if "bucket" not in st.session_state:
        st.session_state["bucket"] = STAR_BUCKETS[0]
    with st.container(key="bucket_bar"):
        for b in STAR_BUCKETS:
            is_active = st.session_state["bucket"] == b
            if st.button(b, key=f"bucketbtn_{b}", width="stretch",
                        type="primary" if is_active else "secondary"):
                st.session_state["bucket"] = b
                st.rerun()
    bucket = st.session_state["bucket"]

# --- Masthead (shown once, small) ---
st.markdown(
    "<div class='masthead'><h1>Book Reviews Intelligence</h1>"
    "<div class='sub'>Helping independent bookshops decide which titles to stock.</div></div>",
    unsafe_allow_html=True,
)

row = stats.loc[stats.title_id == title_id].iloc[0]
book_sent = data["sentiment"][data["sentiment"].title_id == title_id]
overall_net = net_sentiment(book_sent.loc[book_sent.aspect == "overall", "sentiment_label"])
book_reviews = data["reviews"][data["reviews"].title_id == title_id]

# --- Persistent compact header: title, KPIs, verdict, filter -- shown
# above the view branch below, so it never has to be repeated per view. ---
st.markdown(f"<div class='book-title'>{title}</div>", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Reviews read", f"{int(row.review_count):,}",
    help="The number of reader reviews for this title that were fed into every analysis on this page.",
)
k2.metric(
    "Average rating", f"{row.rating_mean:.2f} ★",
    help="Mean of the 1-5 star ratings readers gave this title on the review platform.",
)
k3.metric(
    "Overall sentiment", f"{overall_net:+d}",
    help=(
        "Net whole-review sentiment: % of reviews the sentiment model read as positive, minus % "
        "read as negative, on a -100 (all negative) to +100 (all positive) scale. Independent of "
        "the star rating -- it comes from the review TEXT, not the star click."
    ),
)
k4.metric(
    "Rating dispersion (σ)", f"{row.rating_std:.2f}",
    help=(
        "Standard deviation of this title's star ratings. Measures SPREAD -- how much readers "
        "disagree with each other -- not whether opinion is genuinely bimodal ('love it or hate "
        "it'), which would need the full rating distribution shape, not just this one number. "
        "Typical range in this dataset is roughly 0.7-1.4; higher means less predictable, more "
        "disagreement among readers, independent of whether the average is good or bad."
    ),
)

neg_count = negative_content_aspect_count(data["sentiment"], title_id)
verdict_result = calculate_stock_verdict(
    rating_mean=float(row.rating_mean),
    review_count=int(row.review_count),
    overall_net_sentiment=overall_net,
    rating_std=float(row.rating_std),
    negative_content_aspect_count=neg_count,
)
factor_rows = verdict_factor_rows(
    rating_mean=float(row.rating_mean),
    review_count=int(row.review_count),
    overall_net_sentiment=overall_net,
    rating_std=float(row.rating_std),
    negative_content_aspect_count=neg_count,
)
st.markdown(render_verdict_card(verdict_result, factor_rows), unsafe_allow_html=True)

mask = bucket_mask(book_reviews, bucket)
subset_review_ids = frozenset(book_reviews.loc[mask, "review_id"])
subset_size = len(subset_review_ids)
st.markdown(
    f"<div class='compact-caption'>Analysing <b>{subset_size:,}</b> of {int(row.review_count):,} reviews "
    f"({subset_size / row.review_count:.0%}). Whole-book KPIs remain fixed; aspects, themes and quotes "
    "below reflect this filter.</div>",
    unsafe_allow_html=True,
)

if nav_view == "Overview":
    render_overview(data, title_id, bucket, subset_review_ids, verdict_result, factor_rows, neg_count)
elif nav_view == "Reader language":
    render_reader_language(data, title_id, bucket, subset_review_ids, title_author_map)
elif nav_view == "Review voices":
    render_review_voices(data, title_id, bucket, subset_review_ids, book_reviews, row)
else:
    render_model_quality(data)

st.markdown(f"<div style='text-align:center;color:{MUTED};font-style:italic;margin-top:2rem;border-top:1px solid {RULE};padding-top:1rem;'>Book Reviews Intelligence · an NLP reading of reader sentiment</div>", unsafe_allow_html=True)
