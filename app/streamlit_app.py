"""
streamlit_app.py
================
Book Reviews Intelligence — the prototype dashboard (the brief's required
deliverable). One page per book, showing the whole pipeline's output for
that title: the LLM staff-pick verdict, sentiment broken down by aspect,
the characters and themes readers talk about, and how the sentiment model
scored against star ratings.

Reads only the processed CSVs in data/processed/ — it runs no models, so
it starts instantly and works offline. Run the pipeline first if those
files are missing.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"
sys.path.insert(0, str(REPO / "src"))

# --- Palette (validated diverging pair + inks from the dataviz reference) ---
# Net sentiment is polarity, so it gets the diverging blue<->red pair with a
# neutral-gray midpoint -- never red/green, which colourblind readers can't
# separate. Blue = positive, red = negative.
POSITIVE = "#2a78d6"
NEGATIVE = "#d03b3b"
NEUTRAL = "#898781"
INK = "#0b0b0b"

ASPECT_ORDER = ["plot", "characters", "writing_style", "pacing", "value_price", "physical_quality"]
ASPECT_LABEL = {
    "plot": "Plot",
    "characters": "Characters",
    "writing_style": "Writing style",
    "pacing": "Pacing",
    "value_price": "Value / price",
    "physical_quality": "Physical quality",
}
LABELS = ["negative", "neutral", "positive"]


@st.cache_data
def load_data() -> dict:
    """Load every processed table the dashboard needs. Cached across reruns."""
    read = lambda name: pd.read_csv(PROCESSED / name)
    data = {
        "stats": read("book_stats.csv"),
        "sentiment": read("sentiment_scores.csv"),
        "entities": read("entities_top_by_title.csv"),
        "keybert": read("keywords_by_book.csv"),
        "tfidf": read("tfidf_top_terms.csv"),
    }
    reports_path = PROCESSED / "staff_pick_reports.csv"
    data["reports"] = pd.read_csv(reports_path) if reports_path.exists() else None
    # Ratings only (light) for the evaluation section.
    data["ratings"] = pd.read_csv(PROCESSED / "reviews_selected.csv", usecols=["review_id", "title_id", "rating"])
    return data


def net_sentiment(labels: pd.Series) -> int:
    """%positive - %negative, as a rounded int in [-100, 100]."""
    if labels.empty:
        return 0
    return round(100 * ((labels == "positive").mean() - (labels == "negative").mean()))


def aspect_table(sentiment: pd.DataFrame, title_id: str) -> pd.DataFrame:
    """Net sentiment and mention count per aspect for one book."""
    book = sentiment[sentiment.title_id == title_id]
    rows = []
    for aspect in ASPECT_ORDER:
        labels = book.loc[book.aspect == aspect, "sentiment_label"]
        rows.append({
            "aspect": ASPECT_LABEL[aspect],
            "net": net_sentiment(labels),
            "mentions": int(len(labels)),
        })
    return pd.DataFrame(rows)


def diverging_bars(df: pd.DataFrame):
    """Horizontal diverging bar chart of net sentiment per aspect."""
    df = df[df.mentions > 0].copy()
    df["sign"] = df["net"].apply(lambda v: "positive" if v >= 0 else "negative")
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=3, height=22)
        .encode(
            x=alt.X("net:Q", title="Net sentiment  (−100 … +100)", scale=alt.Scale(domain=[-100, 100])),
            y=alt.Y("aspect:N", sort=[ASPECT_LABEL[a] for a in ASPECT_ORDER], title=None),
            color=alt.Color(
                "sign:N",
                scale=alt.Scale(domain=["positive", "negative"], range=[POSITIVE, NEGATIVE]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("aspect:N", title="Aspect"),
                alt.Tooltip("net:Q", title="Net sentiment"),
                alt.Tooltip("mentions:Q", title="Mentions", format=","),
            ],
        )
        .properties(height=max(160, 34 * len(df)))
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=NEUTRAL).encode(x="x:Q")
    return (zero + bars).properties(height=max(160, 34 * len(df)))


def magnitude_bars(df: pd.DataFrame, value: str, label: str, title: str):
    """Single-hue horizontal magnitude bars (entities / keyword scores)."""
    return (
        alt.Chart(df)
        .mark_bar(cornerRadius=3, color=POSITIVE)
        .encode(
            x=alt.X(f"{value}:Q", title=title),
            y=alt.Y(f"{label}:N", sort="-x", title=None),
            tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q")],
        )
        .properties(height=max(150, 26 * len(df)))
    )


# ---------------------------------------------------------------------------
st.set_page_config(page_title="Book Reviews Intelligence", page_icon="📚", layout="wide")

try:
    data = load_data()
except FileNotFoundError as exc:
    st.error(f"Missing a processed data file: {exc}. Run the pipeline first (see README).")
    st.stop()

stats = data["stats"].sort_values("review_count", ascending=False)

st.title("📚 Book Reviews Intelligence")
st.caption("Helping indie bookshops choose what to shelf — an NLP read on what readers actually think.")

# --- Sidebar: pick a book ---
with st.sidebar:
    st.header("Choose a title")
    title = st.radio("Book", stats.title.tolist(), label_visibility="collapsed")
    title_id = stats.loc[stats.title == title, "title_id"].iloc[0]
    st.markdown("---")
    st.caption(
        "Six curated titles. Amazon reviews are a proxy for general reader "
        "sentiment, not a model of Amazon itself."
    )

row = stats.loc[stats.title_id == title_id].iloc[0]
book_sent = data["sentiment"][data["sentiment"].title_id == title_id]
overall_net = net_sentiment(book_sent.loc[book_sent.aspect == "overall", "sentiment_label"])

# --- Header KPIs ---
st.subheader(title)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Reviews analysed", f"{int(row.review_count):,}")
k2.metric("Average rating", f"{row.rating_mean:.2f} / 5")
k3.metric("Overall net sentiment", f"{overall_net:+d}")
k4.metric("Rating spread (σ)", f"{row.rating_std:.2f}")

st.markdown("---")

# --- Staff-pick report (the product) ---
left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown("### 🏷️ Staff-pick brief")
    st.caption("Written by an LLM from the analysis below — every claim traces to a number here.")
    if data["reports"] is not None and (data["reports"].title_id == title_id).any():
        report = data["reports"].loc[data["reports"].title_id == title_id, "report"].iloc[0]
        st.markdown(
            f"<div style='background:rgba(42,120,214,0.07);border-left:3px solid {POSITIVE};"
            f"padding:1rem 1.2rem;border-radius:6px'>{report}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("No staff-pick report yet. Run `python src/llm_report.py` to generate it.")

with right:
    st.markdown("### 📊 Sentiment by aspect")
    st.caption("Net sentiment = % positive − % negative, across review sentences that mention each aspect.")
    st.altair_chart(diverging_bars(aspect_table(data["sentiment"], title_id)), width='stretch')

st.markdown("---")

# --- Entities + keywords ---
c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown("### 👥 Who & where readers mention")
    ent = (
        data["entities"][data["entities"].title_id == title_id]
        .sort_values("mention_count", ascending=False)
        .head(10)
        .rename(columns={"entity_text": "entity", "mention_count": "mentions"})
    )
    st.altair_chart(magnitude_bars(ent, "mentions", "entity", "Mentions in reviews"), width='stretch')
    st.caption("Named entities (characters, places, authors) extracted by spaCy NER.")

with c2:
    st.markdown("### 🔑 Themes: two methods compared")
    st.caption("The same six books through Bag-of-Words (TF-IDF) vs embeddings (KeyBERT) — the lecture's arc.")
    tfidf = (
        data["tfidf"][data["tfidf"].title_id == title_id].sort_values("rank").head(8)["term"].tolist()
    )
    keybert = (
        data["keybert"][data["keybert"].title_id == title_id].sort_values("rank").head(8)["term"].tolist()
    )
    compare = pd.DataFrame({"TF-IDF (Bag-of-Words)": tfidf, "KeyBERT (embeddings)": keybert})
    st.dataframe(compare, hide_index=True, width='stretch')
    st.caption("TF-IDF leans to single generic words with only 6 documents; KeyBERT returns richer phrases.")

st.markdown("---")

# --- Model evaluation (not book-specific) ---
with st.expander("🎯 How good is the sentiment model?  (evaluation vs star ratings)"):
    from evaluation import rating_to_label  # reuse the Stage-6 mapping

    gold = data["ratings"].copy()
    gold["gold"] = gold["rating"].map(rating_to_label)
    pred = data["sentiment"][data["sentiment"].aspect == "overall"][["review_id", "sentiment_label"]]
    merged = gold.merge(pred, on="review_id", how="inner")

    from sklearn.metrics import f1_score

    maj = merged["gold"].mode()[0]
    baseline_f1 = f1_score(merged["gold"], [maj] * len(merged), labels=LABELS, average="macro", zero_division=0)
    model_f1 = f1_score(merged["gold"], merged["sentiment_label"], labels=LABELS, average="macro", zero_division=0)
    model_acc = (merged["gold"] == merged["sentiment_label"]).mean()

    m1, m2, m3 = st.columns(3)
    m1.metric("Model accuracy", f"{model_acc:.1%}")
    m2.metric("Model macro-F1", f"{model_f1:.3f}", f"{model_f1 - baseline_f1:+.3f} vs baseline")
    m3.metric("Majority baseline macro-F1", f"{baseline_f1:.3f}")
    st.caption(
        f"Ground truth = star ratings (4–5★ positive, 3★ neutral, 1–2★ negative), {len(merged):,} reviews. "
        "The dataset is ~82% positive, so a 'always positive' baseline scores high on **accuracy** while "
        "learning nothing — the model beats it decisively on **macro-F1**, which is the honest headline."
    )

    matrix = (
        merged.groupby(["gold", "sentiment_label"]).size().reset_index(name="n")
    )
    heat = (
        alt.Chart(matrix)
        .mark_rect()
        .encode(
            x=alt.X("sentiment_label:N", title="Predicted", sort=LABELS),
            y=alt.Y("gold:N", title="Actual (from stars)", sort=LABELS),
            color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=alt.Legend(title="Reviews")),
            tooltip=["gold:N", "sentiment_label:N", alt.Tooltip("n:Q", format=",")],
        )
        .properties(height=200)
    )
    text = heat.mark_text(baseline="middle").encode(
        text=alt.Text("n:Q", format=","),
        color=alt.condition("datum.n > 3000", alt.value("white"), alt.value(INK)),
    )
    st.altair_chart(heat + text, width='stretch')
