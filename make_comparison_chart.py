"""
make_comparison_chart.py
=========================
Generates a side-by-side bar chart comparing KeyBERT keywords vs. the
TF-IDF baseline, for one book at a time — the Bag-of-Words vs. Embeddings
comparison called out in the project briefing as a results slide.

Run from the project root (same folder as requirements.txt):
    python make_comparison_chart.py

Output: comparison_chart.png (one PNG per book, saved in the same folder)
"""
import pandas as pd
import matplotlib.pyplot as plt

# Load both result tables
tfidf = pd.read_csv("data/processed/tfidf_top_terms.csv")
keybert = pd.read_csv("data/processed/keywords_by_book.csv")

# Load title names so charts show "Harry Potter", not a hash
titles = (
    pd.read_csv("data/processed/reviews_selected.csv")[["title_id", "title"]]
    .drop_duplicates()
    .set_index("title_id")["title"]
)

N_TERMS = 8  # how many top terms to show per method, per book

for title_id in titles.index:
    book_title = titles[title_id]

    tfidf_top = (
        tfidf[tfidf["title_id"] == title_id]
        .sort_values("rank")
        .head(N_TERMS)
    )
    keybert_top = (
        keybert[keybert["title_id"] == title_id]
        .sort_values("rank")
        .head(N_TERMS)
    )

    if tfidf_top.empty or keybert_top.empty:
        print(f"Skipping {book_title} — missing data in one of the tables.")
        continue

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Left panel: TF-IDF (Bag-of-Words)
    axes[0].barh(tfidf_top["term"][::-1], tfidf_top["score"][::-1], color="#4C72B0")
    axes[0].set_title("TF-IDF (Bag-of-Words)")
    axes[0].set_xlabel("Score")

    # Right panel: KeyBERT (Embeddings)
    axes[1].barh(keybert_top["term"][::-1], keybert_top["score"][::-1], color="#DD8452")
    axes[1].set_title("KeyBERT (Embeddings)")
    axes[1].set_xlabel("Score")

    fig.suptitle(f"Top Terms — {book_title}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    safe_name = "".join(c if c.isalnum() else "_" for c in book_title)[:40]
    out_path = f"comparison_chart_{safe_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")

print("\nDone. Look for comparison_chart_*.png in the project root folder.")
