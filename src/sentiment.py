"""
sentiment.py
============
Sentiment analysis per review, and per aspect once aspects have been
tagged (e.g. plot, pacing, characters, writing style).

Owner: feature/sentiment
TODO: implement once the shared data schema is agreed (see README).
"""


def score_sentiment(reviews):
    """Compute sentiment scores for a list/DataFrame of review texts."""
    raise NotImplementedError


def score_sentiment_by_aspect(reviews_with_aspects):
    """Compute sentiment scores broken down by tagged aspect."""
    raise NotImplementedError


if __name__ == "__main__":
    pass
