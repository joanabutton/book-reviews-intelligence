"""
ner.py
======
Named entity recognition over review text (e.g. characters, places,
authors, series names) to support downstream keyword/aspect analysis.

Owner: feature/ner
TODO: implement once the shared data schema is agreed (see README).
"""


def extract_entities(reviews):
    """Run NER over a list/DataFrame of review texts and return entities."""
    raise NotImplementedError


if __name__ == "__main__":
    pass
