"""
evaluation.py
=============

Purpose
-------
Stage 6 -- the final stage of the NLP workflow taught in class:
Evaluation, using the metrics the lecture names explicitly --
**F1-Score, Precision, Recall**.

Ground truth for free
---------------------
Evaluation normally needs labelled data, which normally means manual
annotation. This dataset avoids that: every review already carries a
1-5 star `rating`, which is the reviewer's own sentiment judgement of
their own text. That gives 9,035 labelled examples at zero annotation
cost:

    4-5 stars  ->  positive
    3 stars    ->  neutral
    1-2 stars  ->  negative

The star rating is a *proxy*, not a gold label, and the difference
matters when reading the numbers -- see "Honest reading" below.

What gets evaluated
-------------------
Only whole-review sentiment, i.e. the rows where `aspect == "overall"`
in the sentiment table. A star rating is a judgement of the review as a
whole, so it cannot serve as ground truth for *per-aspect* sentiment:
a reader can give 5 stars while criticising the pacing. Aspect-level
sentiment is therefore evaluated qualitatively, or would need a small
hand-labelled set.

Honest reading of the results
-----------------------------
Five of the six titles skew heavily positive (see
`progress/05-processed-data-eda-and-fitness-assessment.md`), so the
class distribution is badly imbalanced. Accuracy is therefore a
misleading headline: a model that predicts "positive" unconditionally
will already score well. This module always prints the
**majority-class baseline** alongside the model, and reports
**macro-F1** -- which averages over classes and so punishes ignoring
the minority ones -- as the number to actually quote.

Two further caveats to state rather than bury:

- Disagreement is not purely model error. A 5-star review can contain
  genuinely negative sentences; when the model reads those and the
  rating does not, the model may be right and the label wrong.
- The neutral class (3 stars) is the hardest and the rarest. Expect its
  per-class F1 to be the weakest, and say so.

Usage
-----
    python src/evaluation.py

Runs against `data/processed/sentiment_scores.csv` once `sentiment.py`
produces it. Until then it evaluates the majority-class baseline alone,
which validates the metric plumbing and prints the bar the real model
has to clear.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

POSITIVE = "positive"
NEUTRAL = "neutral"
NEGATIVE = "negative"
LABELS = [NEGATIVE, NEUTRAL, POSITIVE]


def rating_to_label(rating: float) -> str:
    """
    Map a 1-5 star rating to a sentiment class.

    The 4-5 / 3 / 1-2 split is the conventional one for star-rated review
    corpora. 3 stars is treated as neutral rather than dropped: discarding
    it would make the task artificially easy by removing the only genuinely
    ambiguous class.
    """
    if rating >= 4:
        return POSITIVE
    if rating <= 2:
        return NEGATIVE
    return NEUTRAL


def build_gold_labels(reviews: pd.DataFrame) -> pd.DataFrame:
    """Derive the gold-label table `review_id, gold_label` from star ratings."""
    gold = reviews[["review_id", "rating"]].copy()
    gold["gold_label"] = gold["rating"].map(rating_to_label)
    return gold[["review_id", "gold_label"]]


def majority_baseline(gold: pd.Series) -> pd.Series:
    """
    Predict the most frequent class for every example.

    This is the bar any real model must clear. On an imbalanced set it
    scores deceptively well on accuracy and badly on macro-F1, which is
    exactly the contrast worth showing.
    """
    return pd.Series([gold.mode()[0]] * len(gold), index=gold.index)


def evaluate_sentiment(y_true: pd.Series, y_pred: pd.Series, name: str = "model") -> dict:
    """
    Score predictions with precision, recall and F1 -- the three metrics
    Stage 6 of the workflow names.

    Prints a per-class report and confusion matrix, and returns the
    headline figures for comparison across runs.
    """
    print(f"\n--- {name} ---")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            target_names=LABELS,
            zero_division=0,
            digits=3,
        )
    )

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(f"{'':>10}" + "".join(f"{label:>10}" for label in LABELS))
    for label, row in zip(LABELS, matrix):
        print(f"{label:>10}" + "".join(f"{cell:>10,}" for cell in row))

    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    accuracy = (y_true == y_pred).mean()
    print(f"\naccuracy: {accuracy:.3f}   macro-F1: {macro_f1:.3f}  <- quote macro-F1, not accuracy")

    return {"name": name, "accuracy": float(accuracy), "macro_f1": float(macro_f1)}


def load_predictions(processed_dir: Path) -> pd.DataFrame | None:
    """
    Load whole-review sentiment predictions, if `sentiment.py` has run.

    Expects the schema agreed in the README: `title_id, review_id, aspect,
    sentiment_label, sentiment_score`. Returns None when the file is absent
    so the caller can fall back to the baseline alone.
    """
    path = processed_dir / "sentiment_scores.csv"
    if not path.exists():
        return None

    sentiment = pd.read_csv(path)
    overall = sentiment[sentiment["aspect"] == "overall"]
    return overall[["review_id", "sentiment_label"]]


if __name__ == "__main__":
    processed_dir = Path("data/processed")
    reviews = pd.read_csv(processed_dir / "reviews_selected.csv")

    print(f"Stage 6 -- Evaluation over {len(reviews):,} reviews")

    gold = build_gold_labels(reviews)
    distribution = gold["gold_label"].value_counts()
    print("\nGold label distribution (from star ratings):")
    for label in LABELS:
        count = int(distribution.get(label, 0))
        print(f"  {label:>9}: {count:>6,} ({count / len(gold):6.1%})")

    results = [evaluate_sentiment(gold["gold_label"], majority_baseline(gold["gold_label"]), "majority baseline")]

    predictions = load_predictions(processed_dir)
    if predictions is None:
        print(
            "\nNo data/processed/sentiment_scores.csv yet -- baseline only.\n"
            "Once sentiment.py writes that file, re-run this to score the model against it."
        )
    else:
        merged = gold.merge(predictions, on="review_id", how="inner")
        print(f"\nMatched {len(merged):,} of {len(gold):,} reviews to predictions.")
        results.append(evaluate_sentiment(merged["gold_label"], merged["sentiment_label"], "sentiment model"))

    print("\n--- summary ---")
    for result in results:
        print(f"  {result['name']:>20}: accuracy {result['accuracy']:.3f}   macro-F1 {result['macro_f1']:.3f}")
