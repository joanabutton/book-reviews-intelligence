# Project progress log

A chronological record of the decisions made on this project so far, why they were made, and what was tried and rejected along the way. Written to make it easy to explain the process in slides/presentation — each file below is one milestone.

1. [01 — Raw data EDA and shared schema](01-raw-data-eda-and-schema.md)
2. [02 — data_prep.py first implementation](02-data-prep-first-implementation.md)
3. [03 — Statistical title selection, rejected](03-statistical-selection-rejected.md)
4. [04 — Curated title selection and edition merging](04-curated-titles-and-edition-merging.md)
5. [05 — Processed data EDA and dataset fitness assessment](05-processed-data-eda-and-fitness-assessment.md)
6. [06 — Aligning the pipeline with the taught NLP workflow](06-workflow-alignment.md)
7. [07 — Project summary, how to run it, and the key issues found](07-summary-and-key-issues.md) ← **start here** for the overall picture
8. [08 — Named entity recognition (feature/ner)](08-ner-implementation.md)
9. [08 — KeyBERT per-book aggregation fix (cross-review n-gram artifacts)](08-keyword-extraction-per-review-fix.md) *(numbered 08 in its filename too — written independently, not renumbered so as not to disturb the existing file)*
10. [09 — Sentiment results summary (plain-English findings)](09-sentiment_implementation_and_results_summary.md)
11. [10 — Fixing book-title/author self-reference in TF-IDF, KeyBERT and NER](10-keyword-title-self-reference-fix.md)
12. [11 — Decision layer: numerically-consistent brief, deterministic stocking verdict](11-decision-layer-brief-and-verdict.md)

See also: `notebooks/01_eda_raw_data.ipynb` and `notebooks/02_eda_processed_data.ipynb` (the underlying exploratory analyses), `project_brief.md` (the assignment brief), and `README.md` (the current, standing state of the schema and title-selection approach — this log explains how we got there).
