"""
streamlit_app.py
================
Book Reviews Intelligence — the prototype dashboard (the brief's required
deliverable), styled as an indie bookshop's reading room: parchment,
serif type, warm inks. One page per book showing the whole pipeline's
output for that title.

Design note: the palette here is chosen for a warm literary atmosphere
rather than for maximal colourblind separation — a deliberate branding
choice. Sentiment uses olive (approval) vs terracotta (reservation);
everything else is sepia/walnut on parchment.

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

# calculate_stock_verdict is a pure, deterministic function (no model, no
# API) -- safe and cheap to call on every rerun. build_book_context /
# build_fallback_brief are only used in the fallback path (a title with no
# pre-generated row in staff_pick_reports.csv), reusing the exact same
# logic llm_report.py's own batch generation uses, rather than duplicating it.
from llm_report import (
    CONTENT_ASPECTS,
    MIN_ASPECT_SUPPORT,
    VERDICT_ORDER,
    build_book_context,
    build_fallback_brief,
    calculate_stock_verdict,
)
from utils import REVIEW_BOILERPLATE_STOPWORDS, build_title_author_stopwords, term_is_excluded

# Verdicts that map to the existing "good" (olive/approval) stamp colour;
# everything else uses the existing default (terracotta/reservation) stamp
# -- reusing the two colours already in the visual design rather than
# inventing a third for the two new middle verdicts.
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
def wordcloud_png(freqs: dict, width: int = 640, height: int = 320, seed: int = 7):
    def brown(word, font_size, position, orientation, random_state=None, **kw):
        return BROWNS[(hash(word) + font_size) % len(BROWNS)]

    wc = WordCloud(
        width=width, height=height, background_color=PARCHMENT, font_path=FONT_PATH,
        color_func=brown, prefer_horizontal=0.92, relative_scaling=0.5, margin=6,
        random_state=seed, max_words=60,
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
    """
    df = df[df.mentions >= MIN_ASPECT_SUPPORT].copy()
    df["mood"] = df["net"].apply(lambda v: "approval" if v >= 0 else "reservation")
    base = alt.Chart(df).encode(
        y=alt.Y("aspect:N", sort=[ASPECT_LABEL[a] for a in ASPECT_ORDER], title=None,
                axis=alt.Axis(labelFont="Georgia, serif", labelColor=BODY, labelFontSize=14)),
    )
    bars = base.mark_bar(height=11, cornerRadius=2).encode(
        x=alt.X("net:Q", title="reservation  ·  approval", scale=alt.Scale(domain=[-100, 100]),
                axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif",
                              labelColor=MUTED, titleColor=MUTED, grid=False)),
        color=alt.Color("mood:N", scale=alt.Scale(domain=["approval", "reservation"], range=[APPROVAL, RESERVE]), legend=None),
        tooltip=[alt.Tooltip("aspect:N", title="Aspect"), alt.Tooltip("net:Q", title="Net sentiment"),
                 alt.Tooltip("mentions:Q", title="Mentions", format=",")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=RULE, strokeWidth=1.5).encode(x="x:Q")
    return (zero + bars).properties(height=42 * len(df), background=PARCHMENT).configure_view(strokeWidth=0)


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


TYPE_GROUP_COLOR = {"People": BROWNS[0], "Places": BROWNS[2], "Other": BROWNS[4]}


def entity_bar_chart(entities: pd.DataFrame):
    """
    Grouped ranked bar chart of named entities -- replaces the NER word
    cloud with something character names read more precisely as (exact
    spelling matters for a name; a cloud's size-by-frequency layout
    doesn't), grouped by type (People / Places / Other) per the request
    to organise entities by useful type rather than one flat list.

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
    df["order"] = df["type_group"].map({"People": 0, "Places": 1, "Other": 2}).fillna(3)
    df = df.sort_values(["order", "mention_count"], ascending=[True, False])
    label_order = df["entity_text"].tolist()

    row_height = 32  # generous per-entity band height so no label ever needs hiding
    return (
        alt.Chart(df)
        .mark_bar(cornerRadius=2)
        .encode(
            y=alt.Y("entity_text:N", sort=label_order, title=None,
                    scale=alt.Scale(paddingInner=0.4, paddingOuter=0.2),
                    axis=alt.Axis(labelFont="Georgia, serif", labelColor=BODY, labelFontSize=13,
                                  labelOverlap=False, labelLimit=240)),
            x=alt.X("mention_count:Q", title="Mentions",
                    axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=MUTED, titleColor=MUTED, grid=False)),
            color=alt.Color("type_group:N", scale=alt.Scale(domain=list(TYPE_GROUP_COLOR), range=list(TYPE_GROUP_COLOR.values())),
                            legend=alt.Legend(title=None, labelFont="Georgia, serif", orient="top")),
            tooltip=[alt.Tooltip("entity_text:N", title="Entity"), alt.Tooltip("type_group:N", title="Type"),
                     alt.Tooltip("mention_count:Q", title="Mentions", format=",")],
        )
        .properties(height=max(220, row_height * len(df)), background=PARCHMENT)
        .configure_view(strokeWidth=0)
    )


def confusion_chart(matrix: pd.DataFrame):
    heat = alt.Chart(matrix).mark_rect().encode(
        x=alt.X("sentiment_label:N", title="Predicted", sort=LABELS, axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=BODY, titleColor=MUTED)),
        y=alt.Y("gold:N", title="Actual (stars)", sort=LABELS, axis=alt.Axis(labelFont="Georgia, serif", titleFont="Georgia, serif", labelColor=BODY, titleColor=MUTED)),
        color=alt.Color("n:Q", scale=alt.Scale(range=[CARD, LEATHER, INK]), legend=None),
        tooltip=["gold:N", "sentiment_label:N", alt.Tooltip("n:Q", format=",")],
    )
    text = heat.mark_text(baseline="middle", font="Georgia, serif", fontSize=13).encode(
        text=alt.Text("n:Q", format=","),
        color=alt.condition("datum.n > 2500", alt.value(CARD), alt.value(INK)),
    )
    return (heat + text).properties(height=210, background=PARCHMENT).configure_view(strokeWidth=0)


# --- Styling --------------------------------------------------------------
def inject_css():
    st.markdown(f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,700;1,500&family=EB+Garamond:ital@0;1&display=swap');
      .stApp {{ background: {PARCHMENT}; }}
      html, body, [class*="css"], .stMarkdown, p, li, label {{
        font-family: 'EB Garamond', Georgia, serif !important; color: {BODY};
        font-size: 1.06rem; line-height: 1.6;
      }}
      h1, h2, h3, h4 {{ font-family: 'Playfair Display', Georgia, serif !important; color: {INK} !important; font-weight: 700; }}
      h1 {{ font-size: 2.6rem !important; letter-spacing: .5px; }}
      [data-testid="stSidebar"] {{ background: #e8dcc2; border-right: 1px solid {RULE}; }}
      [data-testid="stSidebar"] * {{ color: {BODY}; }}
      .masthead {{ text-align:center; border-top:3px double {LEATHER}; border-bottom:3px double {LEATHER};
        padding:.6rem 0 1rem; margin-bottom:1.4rem; }}
      .masthead .sub {{ font-family:'EB Garamond',serif; font-style:italic; color:{MUTED}; font-size:1.15rem; }}
      .chapter {{ font-family:'Playfair Display',serif; color:{LEATHER}; font-size:1.5rem; margin:1.6rem 0 .3rem;
        border-bottom:1px solid {RULE}; padding-bottom:.25rem; }}
      .chapter .n {{ color:{GILT}; font-style:italic; margin-right:.5rem; }}
      .brief {{ background:{CARD}; border:1px solid {RULE}; border-left:5px solid {LEATHER};
        padding:1.3rem 1.6rem; border-radius:3px; box-shadow:2px 3px 8px rgba(90,60,30,.08); }}
      .brief p {{ font-size:1.08rem !important; font-weight:400 !important; line-height:1.62;
        margin:0 0 .75rem; }}
      .brief p:last-child {{ margin-bottom:0; }}
      .stamp {{ display:inline-block; margin-top:1rem; padding:.35rem 1.1rem; border:2.5px solid {RESERVE};
        color:{RESERVE}; font-family:'Playfair Display',serif; font-weight:700; letter-spacing:1.5px;
        text-transform:uppercase; font-size:.9rem; transform:rotate(-3deg); border-radius:4px; opacity:.85; }}
      .stamp.good {{ border-color:{APPROVAL}; color:{APPROVAL}; }}
      .verdict-scale {{ margin-top:.6rem; font-size:.82rem; color:{MUTED}; letter-spacing:.2px; }}
      .verdict-scale .sep {{ color:{RULE}; margin:0 .3rem; }}
      .verdict-scale .tier.selected {{ color:{INK}; font-weight:700; border-bottom:2px solid {LEATHER}; padding-bottom:1px; }}
      [data-testid="stMetricValue"] {{ font-family:'Playfair Display',serif; color:{INK}; }}
      [data-testid="stMetricLabel"] {{ color:{MUTED}; }}
      blockquote, .voice {{ font-style:italic; color:{BODY}; border-left:2px solid {GILT};
        padding-left:1rem; margin:.4rem 0; }}
      .filter-banner {{ background:{CARD}; border:1px dashed {RULE}; border-radius:4px;
        padding:.7rem 1.1rem; margin:1.2rem 0; font-size:.95rem; color:{BODY}; }}
      .filter-banner b {{ color:{LEATHER}; }}
      .empty-state {{ color:{MUTED}; font-style:italic; padding:.6rem 0; }}
    </style>
    """, unsafe_allow_html=True)


def chapter(n: str, title: str):
    st.markdown(f"<div class='chapter'><span class='n'>{n}</span>{title}</div>", unsafe_allow_html=True)


def verdict_scale_html(selected: str) -> str:
    """
    All five possible verdicts in canonical order, with the one chosen
    for this book bolded and underlined -- so a reader sees where this
    title sits on the full scale, not just an isolated label with no
    sense of the other four options it wasn't given.
    """
    parts = []
    for tier in VERDICT_ORDER:
        cls = "tier selected" if tier == selected else "tier"
        parts.append(f"<span class='{cls}'>{tier}</span>")
    separator = "<span class='sep'>&rsaquo;</span>"
    return f"<div class='verdict-scale'>{separator.join(parts)}</div>"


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
    st.markdown(f"<div style='font-family:Playfair Display,serif;font-size:1.5rem;color:{INK};'>The Reading Room</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-style:italic;color:{MUTED};margin-bottom:1rem;'>choose a title</div>", unsafe_allow_html=True)
    title = st.radio("Book", stats.title.tolist(), label_visibility="collapsed")
    title_id = stats.loc[stats.title == title, "title_id"].iloc[0]
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:.92rem;color:{MUTED};font-style:italic;'>"
        "Six curated titles, read through the reviews of thousands of readers. "
        "Amazon reviews stand in for general reader sentiment.</div>",
        unsafe_allow_html=True,
    )

# --- Masthead ---
st.markdown(
    "<div class='masthead'><h1>Book Reviews Intelligence</h1>"
    "<div class='sub'>Helping independent bookshops decide which titles to stock &mdash; "
    "a clear reading of what thousands of readers actually think about each book, "
    "so limited shelf space goes to the titles worth featuring.</div></div>",
    unsafe_allow_html=True,
)

row = stats.loc[stats.title_id == title_id].iloc[0]
book_sent = data["sentiment"][data["sentiment"].title_id == title_id]
overall_net = net_sentiment(book_sent.loc[book_sent.aspect == "overall", "sentiment_label"])
book_reviews = data["reviews"][data["reviews"].title_id == title_id]

st.markdown(f"<h2 style='font-style:italic;margin-bottom:.2rem;'>{title}</h2>", unsafe_allow_html=True)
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

# --- Review filter -- everything below this point that can respond to it does ---
st.markdown("<hr style='margin:1.4rem 0 .6rem;'>", unsafe_allow_html=True)
f1, f2 = st.columns([2, 3])
with f1:
    bucket = st.radio("Filter reviews by rating", STAR_BUCKETS, horizontal=True, label_visibility="collapsed")
mask = bucket_mask(book_reviews, bucket)
subset_review_ids = frozenset(book_reviews.loc[mask, "review_id"])
subset_size = len(subset_review_ids)
with f2:
    st.markdown(
        f"<div class='filter-banner'>Showing <b>{subset_size:,}</b> of {int(row.review_count):,} reviews "
        f"({subset_size / row.review_count:.0%}) &mdash; <b>{bucket}</b>. The KPIs above are always "
        "whole-book; the aspect chart, themes, and quotes below reflect this filter.</div>",
        unsafe_allow_html=True,
    )
THIN_FILTER_FLOOR = 30
filter_is_thin = 0 < subset_size < THIN_FILTER_FLOOR

# --- The staff pick ---
chapter("I", "The bookseller's brief")
st.markdown(
    f"<div style='color:{MUTED};font-style:italic;margin-bottom:.6rem;'>"
    "Written by ChatGPT (GPT-4o-mini) from the reader-review analysis below &mdash; "
    "not a human review, and every point drawn from the numbers in this page.</div>",
    unsafe_allow_html=True,
)
neg_count = negative_content_aspect_count(data["sentiment"], title_id)
verdict_result = calculate_stock_verdict(
    rating_mean=float(row.rating_mean),
    review_count=int(row.review_count),
    overall_net_sentiment=overall_net,
    rating_std=float(row.rating_std),
    negative_content_aspect_count=neg_count,
)

left, right = st.columns([3, 2], gap="large")
with left:
    if data["reports"] is not None and (data["reports"].title_id == title_id).any():
        body = data["reports"].loc[data["reports"].title_id == title_id, "report"].iloc[0]
    else:
        # Deterministic fallback -- no pre-generated row for this title (a
        # new title added since llm_report.py last ran, or the API was
        # unavailable at generation time). Reuses the exact same
        # context-building logic as the offline generator, so the fallback
        # brief is built from the same facts, just without the LLM's prose.
        context = build_book_context(
            title_id, data["sentiment"], data["keybert"], data["entities"],
            data["stats"], data["book_meta"],
        )
        body = build_fallback_brief(context)

    # Render as uniform paragraphs: strip any markdown emphasis the LLM used
    # so the brief reads at one consistent size/weight throughout.
    paras = [re.sub(r"[*#`]+", "", p).strip() for p in body.split("\n") if p.strip()]
    html = "".join(f"<p>{p}</p>" for p in paras)
    st.markdown(f"<div class='brief'>{html}</div>", unsafe_allow_html=True)

    good = "good" if verdict_result["verdict"] in POSITIVE_VERDICTS else ""
    st.markdown(
        f"<div class='stamp {good}'>Verdict — {verdict_result['verdict']}</div>"
        f"<div style='color:{MUTED};font-size:.85rem;font-style:italic;margin-top:.35rem;'>"
        "Based on rating, review volume, sentiment strength and reader disagreement.</div>"
        + verdict_scale_html(verdict_result["verdict"]),
        unsafe_allow_html=True,
    )
    with st.expander("Why this verdict?"):
        st.caption(
            "A decision heuristic for a shop with limited shelf space, not an objective "
            "judgement of literary merit -- the same fixed rule applied to every title, "
            "not tuned per book."
        )
        for reason in verdict_result["reasons"]:
            st.markdown(f"- {reason}")
with right:
    st.markdown(f"<div style='color:{MUTED};font-style:italic;margin-bottom:.3rem;'>Where approval turns to reservation</div>", unsafe_allow_html=True)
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
    st.caption(
        "Each bar is net sentiment for that aspect: the % of tagged sentences read as positive "
        "('approval') minus the % read as negative ('reservation'), on a −100 to +100 scale, with "
        "zero at the vertical line. Only aspects with enough tagged sentences to trust "
        f"(at least {MIN_ASPECT_SUPPORT}) are shown -- the same floor the brief on the left uses -- "
        "so a title can show fewer than six bars, and this chart never disagrees with what the "
        "brief says about which aspects are reliable."
        + (f" This view reflects the **{bucket}** filter above." if bucket != "All reviews" else "")
    )

# --- Themes + characters ---
chapter("II", "The words readers use")
if bucket != "All reviews":
    st.caption(f"Reflects the **{bucket}** filter above.")
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown(f"<div style='color:{MUTED};font-style:italic;'>Themes &amp; phrases (KeyBERT)</div>", unsafe_allow_html=True)
    kb = (
        data["keybert"][data["keybert"].title_id == title_id] if bucket == "All reviews"
        else filtered_keybert_terms(data["keywords_per_review"], subset_review_ids, title_id, title_author_map)
    )
    if len(kb):
        freqs = dict(zip(kb["term"], kb["score"].clip(lower=0.01)))
        st.image(wordcloud_png(freqs), width='stretch')
    else:
        st.markdown("<div class='empty-state'>No themes surfaced in this filter.</div>", unsafe_allow_html=True)
with c2:
    st.markdown(f"<div style='color:{MUTED};font-style:italic;'>Cast &amp; places (spaCy NER), grouped by type</div>", unsafe_allow_html=True)
    ent = (
        data["entities"][data["entities"].title_id == title_id] if bucket == "All reviews"
        else filtered_entities(data["entities_raw"], subset_review_ids, title_id, title_author_map)
    )
    if len(ent):
        st.altair_chart(entity_bar_chart(ent), width='stretch')
    else:
        st.markdown("<div class='empty-state'>No named entities surfaced in this filter.</div>", unsafe_allow_html=True)
    st.caption("Mention count shows how often readers name something -- not whether they liked it. Pair with the sentiment chart, not read alone.")

# --- Two ways of reading (TF-IDF vs KeyBERT) ---
chapter("III", "Two ways of reading the same shelf")
st.markdown(
    f"<div style='color:{MUTED};font-style:italic;margin-bottom:.4rem;'>"
    "TF-IDF highlights distinctive vocabulary, while KeyBERT aims to preserve meaningful phrases "
    "&mdash; the same reviews, two lenses, deliberately kept different rather than converging on "
    "the same short list of generic words.</div>",
    unsafe_allow_html=True,
)
if bucket == "All reviews":
    tfidf = data["tfidf"][data["tfidf"].title_id == title_id].sort_values("rank").head(10)["term"].tolist()
    keybert = data["keybert"][data["keybert"].title_id == title_id].sort_values("rank").head(10)["term"].tolist()
else:
    tfidf = filtered_tfidf_terms(data["reviews"], subset_review_ids, title_id, title_author_map).sort_values("rank")["term"].tolist()
    keybert = filtered_keybert_terms(data["keywords_per_review"], subset_review_ids, title_id, title_author_map).sort_values("rank")["term"].tolist()
    st.caption(f"Reflects the **{bucket}** filter above.")
t1, t2 = st.columns(2, gap="large")
t1.markdown(f"**TF-IDF** &nbsp;<span style='color:{MUTED}'>· corpus-relative, transparent</span>", unsafe_allow_html=True)
t1.markdown("<br>".join(f"<span style='font-size:1.1rem'>{w}</span>" for w in tfidf) or f"<span class='empty-state'>No distinctive terms in this filter.</span>", unsafe_allow_html=True)
t2.markdown(f"**KeyBERT** &nbsp;<span style='color:{MUTED}'>· richer, meaningful phrases</span>", unsafe_allow_html=True)
t2.markdown("<br>".join(f"<span style='font-size:1.1rem'>{w}</span>" for w in keybert) or f"<span class='empty-state'>No themes surfaced in this filter.</span>", unsafe_allow_html=True)

# --- Voices + ratings ledger ---
chapter("IV", "Voices & the ledger")
v1, v2 = st.columns([3, 2], gap="large")
with v1:
    st.markdown(f"<div style='color:{MUTED};font-style:italic;'>Voices from the reviews, by aspect</div>", unsafe_allow_html=True)
    if bucket != "All reviews":
        st.caption(f"Reflects the **{bucket}** filter above.")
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
            else:
                for txt in quotes.sample(min(3, len(quotes)), random_state=7):
                    snippet = txt.strip()[:220].rsplit(" ", 1)[0]
                    st.markdown(f"<div class='voice'>“{snippet}…”</div>", unsafe_allow_html=True)
with v2:
    st.markdown(f"<div style='color:{MUTED};font-style:italic;'>How the stars fell (whole book)</div>", unsafe_allow_html=True)
    st.altair_chart(rating_chart(book_reviews["rating"]), width='stretch')
    five_star_share = (book_reviews["rating"] == 5).mean()
    st.caption(
        f"{int(row.review_count):,} reviews in total; {five_star_share:.0%} are five-star. "
        "Always the whole-book distribution, not the filter above, so it stays a stable reference "
        "point regardless of which subset is being examined elsewhere on the page."
    )

# --- The measure of the machine (evaluation) ---
chapter("V", "The measure of the machine")
with st.expander("How faithfully does the sentiment model read the stars?", expanded=True):
    from evaluation import rating_to_label

    gold = data["reviews"][["review_id", "rating"]].copy()
    gold["gold"] = gold["rating"].map(rating_to_label)
    pred = data["sentiment"][data["sentiment"].aspect == "overall"][["review_id", "sentiment_label"]]
    merged = gold.merge(pred, on="review_id", how="inner")

    from sklearn.metrics import f1_score

    maj = merged["gold"].mode()[0]
    base_f1 = f1_score(merged["gold"], [maj] * len(merged), labels=LABELS, average="macro", zero_division=0)
    model_f1 = f1_score(merged["gold"], merged["sentiment_label"], labels=LABELS, average="macro", zero_division=0)
    acc = (merged["gold"] == merged["sentiment_label"]).mean()

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{acc:.1%}")
    m2.metric("Macro-F1", f"{model_f1:.3f}", f"{model_f1 - base_f1:+.3f} vs baseline")
    m3.metric("Baseline macro-F1", f"{base_f1:.3f}")
    st.markdown(
        f"<div style='color:{BODY};font-style:italic;'>Ground truth is the star rating itself "
        f"(4–5★ approval, 3★ neutral, 1–2★ reservation), across {len(merged):,} reviews. The shelf "
        "leans ~82% positive, so guessing 'positive' every time scores well on accuracy while learning "
        "nothing — the model earns its keep on macro-F1, the honest measure.</div>",
        unsafe_allow_html=True,
    )
    matrix = merged.groupby(["gold", "sentiment_label"]).size().reset_index(name="n")
    st.altair_chart(confusion_chart(matrix), width='stretch')

st.markdown(f"<div style='text-align:center;color:{MUTED};font-style:italic;margin-top:2rem;border-top:1px solid {RULE};padding-top:1rem;'>Book Reviews Intelligence · an NLP reading of reader sentiment</div>", unsafe_allow_html=True)
