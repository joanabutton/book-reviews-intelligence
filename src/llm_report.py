"""
llm_report.py
=============
Generates the final LLM-written summary / staff-pick style report per
book, using the outputs of NER, keyword extraction, and aspect-level
sentiment as input context.

Owner: feature/llm-report
TODO: implement once the shared data schema is agreed (see README).
"""


def generate_report(book_title, aspects_and_sentiment, keywords, entities):
    """Generate a staff-pick style insight report for a single book."""
    raise NotImplementedError


if __name__ == "__main__":
    pass
