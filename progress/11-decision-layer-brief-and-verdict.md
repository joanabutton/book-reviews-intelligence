**Date:** 2026-07-26

## What this pass addressed

A second review round on the dashboard asked for the "decision layer" — the staff-pick brief and stocking verdict — to be made numerically trustworthy rather than left entirely to the LLM's own judgement, plus clearer KPI labelling and an explicit caching/fallback story. Word clouds, NER, the quotation section, model evaluation, and the overall visual design were explicitly out of scope for this pass.

## 1. Making the brief numerically consistent

The risk with the previous design: the LLM was handed raw per-aspect numbers and asked to write prose *and* decide which aspect was strongest/weakest, whether the weakest was actually bad or just less-praised, and what audience to suggest — several judgement calls in one pass, each a chance to misstate something a bookseller might then repeat to a customer.

Fixed by moving every judgement call into Python, in `build_book_context()` (`src/llm_report.py`):

- `strongest_approval` / `weakest_aspect` — plain `max()`/`min()` over that book's content-aspect scores.
- Whether the weakest aspect is genuinely negative (net < 0) or merely *least praised* (still net-positive) — decided up front, then handed to the LLM as an already-correct sentence: *"The clearest recurring weakness is pacing (net -16)"* vs. *"Every tracked literary aspect is net-positive; the least strongly praised is characters (net +35, still positive overall)."*
- `negative_content_aspects` / `positive_content_aspects` — plain list comprehensions.
- `audience_signal` — derived **only** from the book's own catalogued `categories` field (e.g. `"Juvenile Fiction"` → *"young readers and family/read-aloud audiences"*), never invented.

These become a `facts` list of finished English sentences — the LLM's job is to turn already-true facts into flowing prose, not to compute the comparisons itself. This is the actual enforcement mechanism for the brief's rules ("never call a positive aspect a weakness," "never name the wrong aspect as the main weakness") — asking an LLM to both compare six numbers and write good prose is a bet against its reliability; asking it to narrate five pre-decided facts is not.

`CONTENT_ASPECTS` (plot, characters, writing_style, pacing) and `EDITION_ASPECTS` (value_price, physical_quality) are kept as two separate lists throughout, and the prompt explicitly forbids blending a literary claim with an edition/product one.

Output: three labelled parts (*Why it may sell* / *What may hold it back* / *Who to hand-sell it to*), 120–180 words, no verdict line (see below).

**Verified**: `--dry-run` against all six real books first (no API cost) confirmed every `facts` list obeyed the phrasing rules. Six real generations then measured 149–169 words each, inside the requested range.

## 2. `calculate_stock_verdict()` — deterministic, separate from the LLM

Previously the "verdict" (Feature prominently / etc.) was a line the LLM wrote as part of its prose — meaning the one thing closest to an actual stocking decision was the least constrained part of the output. Pulled it out entirely into a pure function with no model in the loop:

```python
calculate_stock_verdict(rating_mean, review_count, overall_net_sentiment,
                        rating_std, negative_content_aspect_count)
-> {"verdict": str, "reasons": [str, ...]}
```

Five verdicts, fixed thresholds (a 200-review confidence floor; `rating_std >= 1.15` counted as "divisive," since above that a title's own review-to-review disagreement outweighs a single mean rating being trustworthy on its own):

Calibrated against the six real books before finalizing thresholds:

| Book | rating | σ | overall sentiment | negative aspects | Verdict |
|---|---|---|---|---|---|
| Harry Potter | 4.69 | 0.77 | +78 | 0 | Feature prominently |
| Wizard of Oz | 4.53 | 0.85 | +83 | 0 | Feature prominently |
| Narnia | 4.61 | 0.82 | +71 | 0 | Feature prominently |
| Lord of the Rings | 4.56 | 1.00 | +69 | 1 (pacing) | Stock confidently |
| Alice in Wonderland | 4.23 | 1.10 | +66 | 0 | Stock confidently |
| A Feast for Crows | 3.36 | **1.39** | +5 | **3** | Monitor reader response |

Three distinct verdicts across six books, matching this project's own established finding from milestone 05 that *A Feast for Crows* is the one genuinely divisive title in the set — not simply "worse," but a title whose reviewers disagree with each other more than usual.

The dashboard's `.stamp` element is visually unchanged (same rotated-stamp CSS; the two new middle verdicts map onto the existing terracotta state rather than inventing a third colour) but is now computed **live** in `streamlit_app.py` from the same sentiment/book_stats data already driving the rest of the page — not a value baked into the CSV at generation time, so it cannot drift out of sync with the numbers shown next to it. Added the required *"Based on rating, review volume, sentiment strength and reader disagreement"* line, and a `st.expander("Why this verdict?")` listing the `reasons` plus an explicit "this is a heuristic, not an objective judgement" disclaimer.

## 3. KPI clarity

Added `help=` tooltips to all four metric tiles. Specifically inspected what the "Divisiveness (σ)" tile actually computed: `rating_std`, the standard deviation of star ratings — a **spread** statistic. It cannot distinguish a book where opinion is moderately scattered from one that's genuinely bimodal ("love it or hate it"), since that would need the shape of the rating distribution, not just its spread. Renamed to **"Rating dispersion (σ)"**, with help text stating the typical range in this dataset (~0.7–1.4) and what a high value does and doesn't imply.

## 4. Caching and a deterministic fallback

Checked first whether there was actually a live-caching problem: the dashboard never calls OpenAI at all — only `llm_report.py`'s own offline batch script does, and the dashboard just reads the pre-generated `staff_pick_reports.csv` under `@st.cache_data`. So the "re-requested on every rerun" risk didn't exist in the current architecture; documented that explicitly in the function's docstring rather than leaving it implicit.

What *was* missing: a graceful path for a title with no row in the CSV (a new title added since the script last ran, or the API unavailable when it did). Added `build_fallback_brief()` — a fully deterministic, template-based brief built from the exact same `facts` list used to prompt the LLM, no API call. `generate_report()` now falls back to it if the OpenAI call raises for any reason; the dashboard also calls it directly (reusing `build_book_context()`) for any title missing a report row, so a bookseller never sees a raw error or a "run this script" message.

**Verified**: temporarily removed `staff_pick_reports.csv` entirely and re-ran Streamlit's `AppTest` across all six books — zero exceptions, fallback brief rendered for every title — then restored the real file and re-verified against it.

## Outcome

Committed on `feature/decision-layer-brief`, PR #14 — **stacked on PR #13** (the brief's prompt reads `keywords_by_book.csv`, so it depends on #13's title-self-reference cleanup as input; merge #13 first). Touches `src/llm_report.py` (rewritten), `app/streamlit_app.py` (KPI labels, verdict wiring, fallback path; `split_verdict()` removed as dead code), and regenerates `staff_pick_reports.csv`.
