"""
Generate the three supporting slide visuals from the project's real
processed data, in the app's own editorial palette.

Colour decisions were validated with the dataviz skill's validator
(scripts/validate_palette.js) rather than eyeballed:

- The diverging heatmap's two arms (terracotta negative / olive positive)
  each PASS lightness-monotonicity, adjacent-dL, single-hue and
  light-end-contrast against the cream surface. Olive-vs-terracotta is
  NOT CVD-safe as a *categorical* pair (dE 1.8 under protanopia -- the
  classic red-green confusion), so polarity is never carried by colour
  alone: every cell also shows its signed number, and below-evidence
  cells are grey with an explicit dash.
- The pipeline diagram therefore does NOT colour-code four roles
  (that palette failed CVD separation outright). It uses one olive
  accent for the stages that actually drive the product, neutral for the
  rest, plus a text role label under every box.
- The review-count chart is a single nominal series, so every bar takes
  the same hue -- colouring bars by their own value would spend the
  identity channel re-encoding what bar length already shows.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"
OUT = REPO / "slides"
sys.path.insert(0, str(REPO / "src"))

from llm_report import CONTENT_ASPECTS, MIN_ASPECT_SUPPORT

# --- Palette (the app's own constants) ---------------------------------
SURFACE = "#FCF9F6"
INK = "#2e2013"
BODY = "#4a3826"
MUTED = "#7a6a52"
RULE = "#e4d8c0"
LEATHER = "#8a5a2b"
OLIVE = "#5c6b3d"
NEUTRAL = "#b9ae99"     # below-evidence-floor cells / non-accent boxes

# Validated diverging arms (see module docstring)
NEG_ARM = ["#d9a893", "#c4866c", "#ad6549", "#8f3f22"]   # light -> dark
POS_ARM = ["#a8b38b", "#8f9b70", "#75825a", "#5c6b3d"]   # light -> dark

SERIF = ["Georgia", "Times New Roman", "DejaVu Serif", "serif"]
SANS = ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans", "sans-serif"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": SANS,
    "text.color": BODY,
    "axes.labelcolor": BODY,
    "xtick.color": MUTED,
    "ytick.color": BODY,
})


def net(labels: pd.Series) -> int:
    if labels.empty:
        return 0
    return round(100 * ((labels == "positive").mean() - (labels == "negative").mean()))


def load():
    return (
        pd.read_csv(PROCESSED / "sentiment_scores.csv"),
        pd.read_csv(PROCESSED / "book_stats.csv").sort_values("review_count", ascending=False),
    )


SHORT = {
    "Harry Potter and the Sorcerer's Stone": "Harry Potter",
    "The Lord of the Rings": "Lord of the Rings",
    "A Feast for Crows (A Song of Ice and Fire, Book Four)": "A Feast for Crows",
    "Alice's Adventures in Wonderland": "Alice in Wonderland",
    "The Wonderful Wizard of Oz": "Wizard of Oz",
    "The Lion, the Witch and the Wardrobe": "Narnia",
}
ASPECT_LABEL = {"plot": "Plot", "characters": "Characters",
                "writing_style": "Writing style", "pacing": "Pacing"}


# =======================================================================
# 1. Per-book aspect heatmap (slide 8)
# =======================================================================
def aspect_heatmap(sentiment, stats):
    titles = stats["title"].tolist()
    grid = np.full((len(titles), len(CONTENT_ASPECTS)), np.nan)
    for i, t in enumerate(titles):
        tid = stats.loc[stats.title == t, "title_id"].iloc[0]
        book = sentiment[sentiment.title_id == tid]
        for j, a in enumerate(CONTENT_ASPECTS):
            lab = book.loc[book.aspect == a, "sentiment_label"]
            if len(lab) >= MIN_ASPECT_SUPPORT:
                grid[i, j] = net(lab)

    # Diverging colormap from the two validated arms through a neutral
    # midpoint -- equal steps per arm, grey (not a hue) at zero.
    cmap = LinearSegmentedColormap.from_list(
        "olive_terracotta",
        list(zip(np.linspace(0, 0.5, 5),
                 NEG_ARM[::-1] + ["#efe9df"]))
        + list(zip(np.linspace(0.5, 1, 5)[1:], POS_ARM)),
    )
    vmax = 60  # symmetric so zero sits exactly at the neutral midpoint

    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    masked = np.ma.masked_invalid(grid)
    cmap.set_bad(NEUTRAL)
    ax.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

    # 2px surface gap between cells, per the mark spec
    ax.set_xticks(np.arange(-0.5, len(CONTENT_ASPECTS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(titles), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2.5)
    ax.tick_params(which="minor", length=0)

    for i in range(len(titles)):
        for j in range(len(CONTENT_ASPECTS)):
            v = grid[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        color="#6c6354", fontsize=12)
            else:
                # Direct value in every cell: polarity is never colour-alone
                strong = abs(v) > 33
                ax.text(j, i, f"{int(v):+d}", ha="center", va="center",
                        color=SURFACE if strong else INK,
                        fontsize=12.5, fontweight="bold" if strong else "normal")

    ax.set_xticks(range(len(CONTENT_ASPECTS)))
    ax.set_xticklabels([ASPECT_LABEL[a] for a in CONTENT_ASPECTS], fontsize=11.5)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(len(titles)))
    ax.set_yticklabels([SHORT.get(t, t) for t in titles], fontsize=11.5)
    ax.tick_params(axis="both", which="major", length=0, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)

    # Title/subtitle placed in figure coords at explicit, non-overlapping y
    # (an axes-relative title with pad collided with the fig.text subtitle).
    fig.text(0.035, 0.965, "Net sentiment by literary aspect, per title",
             fontsize=15, fontfamily="serif", color=INK, fontweight="bold", va="top")
    fig.text(0.035, 0.885,
             "% positive − % negative, from review sentences.  "
             "“—” = fewer than 15 tagged sentences, too little evidence to report.",
             fontsize=9.5, color=MUTED, va="top")
    fig.text(0.035, 0.075,
             "Pacing is the only aspect that changes sign across the shelf.  "
             "A Feast for Crows is the one title negative on three of four aspects.",
             fontsize=10, color=BODY, va="top")
    fig.subplots_adjust(left=0.19, right=0.98, top=0.755, bottom=0.135)
    p = OUT / "slide8_aspect_heatmap.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# =======================================================================
# 2. Review-count bar chart (slide 3)
# =======================================================================
def review_counts(stats):
    d = stats.sort_values("review_count", ascending=True)
    labels = [SHORT.get(t, t) for t in d["title"]]
    vals = d["review_count"].to_numpy()

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    # One nominal series -> every bar the same hue (never colour by value)
    ax.barh(labels, vals, color=LEATHER, height=0.62, zorder=3)

    for y, v in enumerate(vals):
        ax.text(v + max(vals) * 0.012, y, f"{int(v):,}", va="center",
                fontsize=11.5, color=INK, fontweight="bold")

    ax.set_xlim(0, max(vals) * 1.13)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=8, labelsize=11.5)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.text(0.035, 0.965, "9,035 reviews across six curated titles",
             fontsize=15, fontfamily="serif", color=INK, fontweight="bold", va="top")
    fig.text(0.035, 0.885,
             "Merged from 21 raw Amazon edition listings. Uneven volume is a stated limitation: "
             "Harry Potter has ~10× Narnia.",
             fontsize=9.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.80, bottom=0.06)
    p = OUT / "slide3_review_counts.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# =======================================================================
# 3. Pipeline diagram (slide 4)
# =======================================================================
def pipeline(bare: bool = False):
    """
    `bare=True` omits the internal title/subtitle, for embedding under a
    slide that already carries the same heading -- otherwise the deck
    shows the title twice.
    """
    # (stage no., stage name, module, role label, drives_product)
    stages = [
        ("1", "Data\nacquisition", "data_prep.py", "prepares", False),
        ("2", "Text\nprocessing", "text_processing.py", "prepares", False),
        ("3", "Text\nrepresentation", "representation.py", "baseline shown\nfor comparison", False),
        ("4", "Neural NLP", "spaCy · KeyBERT\ntransformers · LLM", "pretrained models\nstage 5 runs on", False),
        ("5", "NLP tasks", "ner · keyword_extraction\nsentiment · llm_report", "drives the brief\n+ verdict", True),
        ("6", "Evaluation", "evaluation.py", "scores overall\nsentiment only", False),
    ]

    fig, ax = plt.subplots(figsize=(13.2, 2.7 if bare else 3.6))
    ax.set_xlim(0, len(stages) * 10)
    # Lower bound trimmed to the actual content extent -- the previous
    # 0-10 range left a large empty band under the role labels. When bare,
    # the upper bound drops too, since there is no title to leave room for.
    ax.set_ylim(1.0, 8.1 if bare else 10)
    ax.axis("off")

    bw, bh, gap = 8.4, 4.5, 1.6
    for i, (num, name, module, role, accent) in enumerate(stages):
        x = i * (bw + gap) + 0.5
        y = 3.1
        edge = OLIVE if accent else RULE
        ax.add_patch(FancyBboxPatch(
            (x, y), bw, bh,
            boxstyle="round,pad=0.02,rounding_size=0.45",
            facecolor="#FBF9F5" if not accent else "#eef0e6",
            edgecolor=edge, linewidth=2.4 if accent else 1.2, zorder=3,
        ))
        # Stage number: small serif accent
        ax.text(x + 0.55, y + bh - 0.75, num, fontsize=11, color=OLIVE if accent else MUTED,
                fontfamily="serif", fontstyle="italic", zorder=4)
        ax.text(x + bw / 2, y + bh - 1.45, name, ha="center", va="top",
                fontsize=12, color=INK, fontfamily="serif",
                fontweight="bold" if accent else "normal", zorder=4)
        ax.text(x + bw / 2, y + 0.95, module, ha="center", va="center",
                fontsize=7.6, color=MUTED, family="monospace", zorder=4)
        # Role stated in TEXT, not by hue -- the four-role colour split
        # failed CVD separation, so it is not encoded by colour at all.
        ax.text(x + bw / 2, y - 1.15, role, ha="center", va="top",
                fontsize=8.8, color=OLIVE if accent else MUTED,
                fontweight="bold" if accent else "normal", zorder=4)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + bw + gap - 0.15, y + bh / 2),
                        xytext=(x + bw + 0.15, y + bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color=RULE, lw=1.6))

    # Both sit above the boxes' top edge (y = 3.1 + 4.5 = 7.6); the
    # subtitle previously ran into them.
    if not bare:
        ax.text(0.5, 9.75, "Six stages — and what each one actually feeds",
                fontsize=15.5, color=INK, fontfamily="serif", fontweight="bold", va="top")
        ax.text(0.5, 8.55,
                "Stages 1–2 prepare the data · stage 3 is a methodological baseline shown for contrast · "
                "stage 5 drives the product · stage 6 checks one component honestly.",
                fontsize=10, color=MUTED, va="top")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    p = OUT / ("slide4_pipeline_bare.png" if bare else "slide4_pipeline.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


if __name__ == "__main__":
    sentiment, stats = load()
    for path in (aspect_heatmap(sentiment, stats), review_counts(stats),
                 pipeline(), pipeline(bare=True)):
        print("wrote", path)
