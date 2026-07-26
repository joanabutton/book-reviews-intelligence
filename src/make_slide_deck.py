"""
Build the 10-slide deck (.pptx) for the Book Reviews Intelligence project.

Generates an EDITABLE PowerPoint -- every text box is real text, not an
image -- so wording can be tweaked and the two screenshot placeholders
filled in before exporting to PDF for submission.

Content is deliberately kept in sync with what the app actually ships:
literary aspects only (no price/edition), the four-view navigation, and
the per-book aspect figures that `make_slide_visuals.py` renders from the
same processed CSVs. Run that script first -- this one embeds its PNGs.

    python src/make_slide_visuals.py     # charts
    python src/make_slide_deck.py        # this deck
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parent.parent
SLIDES = REPO / "slides"
OUT = SLIDES / "Book_Reviews_Intelligence_Deck_v2.pptx"

# --- Palette (the app's own) -------------------------------------------
SURFACE = RGBColor(0xFC, 0xF9, 0xF6)
CARD = RGBColor(0xFB, 0xF9, 0xF5)
INK = RGBColor(0x2E, 0x20, 0x13)
BODY = RGBColor(0x4A, 0x38, 0x26)
MUTED = RGBColor(0x7A, 0x6A, 0x52)
RULE = RGBColor(0xE4, 0xD8, 0xC0)
LEATHER = RGBColor(0x8A, 0x5A, 0x2B)
OLIVE = RGBColor(0x5C, 0x6B, 0x3D)
TERRA = RGBColor(0xA2, 0x47, 0x2B)

DISPLAY = "Georgia"        # editorial serif, matches the app's Lora role
SANS = "Segoe UI"          # interface sans, matches the app's Inter role

W, H = Inches(13.333), Inches(7.5)   # 16:9
M = Inches(0.62)                     # outer margin


def _txbox(slide, x, y, w, h, *, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def _para(tf, text, *, size, color, font=SANS, bold=False, italic=False,
          space_after=6, space_before=0, first=False, align=PP_ALIGN.LEFT,
          line=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    if line:
        p.line_spacing = line
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.name = font
    run.font.bold = bold
    run.font.italic = italic
    return p


def _bullets(tf, items, *, size=15, color=BODY, first=False, space_after=9, line=1.25):
    """items: list of str, or (lead_bold, rest) tuples."""
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if (first and i == 0) else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line
        dot = p.add_run()
        dot.text = "•   "
        dot.font.size = Pt(size)
        dot.font.color.rgb = LEATHER
        dot.font.name = SANS
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.size = Pt(size)
            r1.font.color.rgb = INK
            r1.font.name = SANS
            r1.font.bold = True
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
            r2.font.name = SANS
        else:
            r = p.add_run()
            r.text = item
            r.font.size = Pt(size)
            r.font.color.rgb = color
            r.font.name = SANS
    return tf


def _bg(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = SURFACE


def _rule(slide, y, x=M, w=None):
    w = w or (W - 2 * M)
    ln = slide.shapes.add_connector(1, x, y, x + w, y)
    ln.line.color.rgb = RULE
    ln.line.width = Pt(1)
    return ln


def _footer(slide, n):
    tf = _txbox(slide, M, H - Inches(0.46), W - 2 * M, Inches(0.3))
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "Book Reviews Intelligence — NLP prototype for independent bookshops"
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    r.font.name = SANS
    tf2 = _txbox(slide, W - M - Inches(1.6), H - Inches(0.46), Inches(1.6), Inches(0.3))
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = f"Slide {n} / 10"
    r2.font.size = Pt(9)
    r2.font.color.rgb = MUTED
    r2.font.name = SANS


def _header(slide, num, kicker, title, n, sub=None):
    """Standard slide header: numeral + kicker, title, optional subtitle."""
    tf = _txbox(slide, M, Inches(0.44), W - 2 * M, Inches(0.34))
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = f"{num}   {kicker}"
    r.font.size = Pt(10.5)
    r.font.color.rgb = LEATHER
    r.font.name = SANS
    r.font.bold = True

    tf2 = _txbox(slide, M, Inches(0.82), W - 2 * M, Inches(0.62))
    _para(tf2, title, size=30, color=INK, font=DISPLAY, bold=True, first=True, space_after=0)

    y = Inches(1.52)
    if sub:
        tf3 = _txbox(slide, M, y, W - 2 * M, Inches(0.36))
        _para(tf3, sub, size=13, color=MUTED, first=True, space_after=0)
        y = Inches(1.92)
    _rule(slide, y)
    _footer(slide, n)
    return y + Inches(0.24)


def _placeholder(slide, x, y, w, h, label):
    """A labelled box for a screenshot the build can't capture itself."""
    box = slide.shapes.add_shape(5, x, y, w, h)  # 5 = ROUNDED_RECTANGLE
    box.fill.solid()
    box.fill.fore_color.rgb = CARD
    box.line.color.rgb = LEATHER
    box.line.width = Pt(1.25)
    box.line.dash_style = 2  # dashed
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(12)
    r.font.color.rgb = LEATHER
    r.font.name = SANS
    r.font.bold = True
    return box


def _pic(slide, name, x, y, w):
    p = SLIDES / name
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing — run `python src/make_slide_visuals.py` first."
        )
    return slide.shapes.add_picture(str(p), x, y, width=w)


def _card(slide, x, y, w, h, *, accent=LEATHER, fill=CARD):
    box = slide.shapes.add_shape(5, x, y, w, h)
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = RULE
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    bar = slide.shapes.add_shape(1, x, y, Emu(int(Inches(0.055))), h)
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False
    return box


def _table(slide, x, y, w, rows, *, col_w, head=True, row_h=Inches(0.34),
           size=12, highlight_row=None, right_align_cols=()):
    n_r, n_c = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_r, n_c, x, y, w, row_h * n_r)
    tbl = shape.table
    tbl.first_row = head
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = cw
    for i, row in enumerate(rows):
        tbl.rows[i].height = row_h
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0 and head:
                cell.fill.fore_color.rgb = RGBColor(0xF0, 0xE9, 0xD5)
            elif highlight_row is not None and i == highlight_row:
                cell.fill.fore_color.rgb = RGBColor(0xF7, 0xE7, 0xE0)
            else:
                cell.fill.fore_color.rgb = CARD
            p = cell.text_frame.paragraphs[0]
            # Only numeric columns are right-aligned; prose columns stay
            # left, which is what the first render got wrong.
            p.alignment = PP_ALIGN.RIGHT if j in right_align_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = SANS
            r.font.bold = (i == 0 and head) or (highlight_row is not None and i == highlight_row)
            r.font.color.rgb = INK if (i == 0 and head) else BODY
    return shape


# =======================================================================
prs = Presentation()
prs.slide_width, prs.slide_height = W, H
blank = prs.slide_layouts[6]


# --- 1. Title ----------------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
tf = _txbox(s, M, Inches(1.15), Inches(7.3), Inches(0.4))
_para(tf, "NLP PROJECT PROTOTYPE", size=12, color=LEATHER, bold=True, first=True, space_after=0)

# Title and subtitle in SEPARATE boxes at explicit y positions: sharing
# one box let the wrapped 2-line title push the subtitle over the rule
# and the author line beneath it.
tf = _txbox(s, M, Inches(1.5), Inches(7.4), Inches(1.55))
_para(tf, "Book Reviews Intelligence", size=42, color=INK, font=DISPLAY, bold=True,
      first=True, space_after=0, line=1.05)

tf = _txbox(s, M, Inches(3.12), Inches(7.4), Inches(0.85))
_para(tf, "From raw Amazon reviews to a shelf-ready stocking decision for independent bookshops",
      size=16, color=MUTED, font=DISPLAY, italic=True, first=True, space_after=0, line=1.3)

_rule(s, Inches(4.12), x=M, w=Inches(7.4))

tf = _txbox(s, M, Inches(4.32), Inches(7.4), Inches(0.4))
_para(tf, "Chetan Bissessur  ·  Joana Button  ·  João Araújo  ·  Mafalda Costa",
      size=13, color=BODY, first=True, space_after=0)

tf = _txbox(s, M, Inches(4.95), Inches(7.4), Inches(1.6))
for lead, val in [
    ("Live prototype   ", "https://book-reviews-intelligence-embaai2.streamlit.app/"),
    ("Video (3 min)   ", "<< ADD LINK — REQUIRED BY THE BRIEF >>"),
    ("Code   ", "github.com/joanabutton/book-reviews-intelligence"),
]:
    p = tf.add_paragraph()
    p.space_after = Pt(8)
    r1 = p.add_run(); r1.text = lead
    r1.font.size = Pt(11); r1.font.color.rgb = LEATHER; r1.font.name = SANS; r1.font.bold = True
    r2 = p.add_run(); r2.text = val
    r2.font.size = Pt(12); r2.font.name = SANS
    r2.font.color.rgb = TERRA if "ADD LINK" in val else BODY
    r2.font.bold = "ADD LINK" in val

_placeholder(s, Inches(8.4), Inches(1.35), Inches(4.35), Inches(4.9),
             "PASTE SCREENSHOT\n\nApp — Overview view\n(header card + KPIs + verdict)")
_footer(s, 1)


# --- 2. Problem & context ---------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "02", "PROBLEM & CONTEXT", "Why an indie bookshop needs this", 2,
            sub="Limited shelf space, no analytics team — and every slot is a bet.")
tf = _txbox(s, M, y, Inches(7.5), Inches(4.2))
_bullets(tf, [
    ("Reader reviews are a free, large-scale signal", " of what readers actually loved — but nobody can read 3,664 reviews for one title."),
    ("Star ratings don't say why.", " A 4.7 average can't tell a bookseller whether to hand-sell on plot, characters or prose — or warn a customer about pacing."),
    ("NLP turns noisy text into a structured read:", " what readers praise, what they don't, and how confident we should be."),
    ("Amazon reviews are a proxy for reader sentiment", ", not a study of Amazon retail — the same pipeline runs on reviews from any source."),
], first=True, size=15)

_card(s, Inches(8.35), y + Inches(0.4), Inches(4.4), Inches(1.75), accent=OLIVE)
tf = _txbox(s, Inches(8.62), y + Inches(0.62), Inches(4.0), Inches(1.4))
_para(tf, "THE BET THIS PROJECT MAKES", size=10, color=LEATHER, bold=True, first=True, space_after=7)
_para(tf, "A fast, evidence-backed signal is more useful to a bookseller than gut feel alone — or a star average alone.",
      size=14, color=BODY, line=1.3, space_after=0)


# --- 3. Data sources ---------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "03", "DATA SOURCES", "Six curated titles — and why curated, not algorithmic", 3)
_pic(s, "slide3_review_counts.png", M, y - Inches(0.05), Inches(7.15))

tf = _txbox(s, Inches(8.15), y + Inches(0.05), Inches(4.6), Inches(4.4))
_para(tf, "WE TRIED TO PICK TITLES ALGORITHMICALLY FIRST — AND REJECTED IT",
      size=10, color=LEATHER, bold=True, first=True, space_after=9)
_bullets(tf, [
    "A statistical rule (review volume + rating dispersion) meant to surface “popular but polarised” books instead surfaced political advocacy titles — dispersion can't tell “divisive on literary merit” from “divisive on politics.”",
    "Genre filtering didn't rescue it: the metadata tags Harry Potter only as “Juvenile Fiction.”",
    "Edition duplication was severe — 7 Lord of the Rings boxed-set listings summed to ~13,000 rows but held only ~1,862 distinct reviews.",
], size=12.5, space_after=8, line=1.22)
_para(tf, "Sources: Amazon Books Reviews (Kaggle) + book metadata (title, authors, categories, publisher).",
      size=11, color=MUTED, space_before=8, space_after=0, line=1.25)


# --- 4. Pipeline -------------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "04", "NLP PIPELINE OVERVIEW", "Six stages — and what each one actually feeds", 4)
tf = _txbox(s, M, y - Inches(0.06), W - 2 * M, Inches(0.4))
_para(tf, "Stages 1–2 prepare the data · stage 3 is a methodological baseline shown for contrast · "
          "stage 5 drives the product · stage 6 checks one component honestly.",
      size=12.5, color=MUTED, first=True, space_after=0)
# The "bare" variant: the full-size PNG carries its own title, which
# would duplicate this slide's heading.
_pic(s, "slide4_pipeline_bare.png", M, y + Inches(0.5), W - 2 * M)
tf = _txbox(s, M, H - Inches(1.75), W - 2 * M, Inches(0.9))
_para(tf, "Two text columns come out of stage 2 and feed different consumers: cleaned text (natural casing, "
          "punctuation intact) drives spaCy, KeyBERT and the sentiment model; lemmatised text drives TF-IDF.",
      size=12.5, color=BODY, first=True, space_after=0, line=1.3)


# --- 5. Methods & models ----------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "05", "METHODS & MODELS", "Each method, and exactly where its output is used", 5)
rows = [
    ["Task", "Method / model", "Where it contributes"],
    ["Keyword baseline", "TF-IDF (scikit-learn)", "“TF-IDF vs KeyBERT” comparison only — never the brief or verdict"],
    ["Named entities", "spaCy en_core_web_sm", "“People and places readers mention” chart; context for the brief"],
    ["Keyphrases", "KeyBERT + all-MiniLM-L6-v2", "Reader-language view; a direct input to the brief"],
    ["Aspect + overall sentiment", "cardiffnlp/twitter-roberta-base-sentiment-latest", "Aspect chart, the brief's facts, the verdict — the only output scored"],
    ["Staff-pick synthesis", "OpenAI GPT-4o-mini", "Turns pre-computed facts into prose — never decides the numbers"],
    ["Evaluation", "scikit-learn precision / recall / F1", "Macro-F1 0.548 vs 0.301 majority baseline (accuracy 77.7%)"],
]
_table(s, M, y + Inches(0.05), W - 2 * M, rows,
       col_w=[Inches(2.35), Inches(3.85), Inches(5.9)], row_h=Inches(0.52), size=12)
tf = _txbox(s, M, H - Inches(1.15), W - 2 * M, Inches(0.6))
_para(tf, "Every pretrained model is pinned as a named constant (MODEL_NAME) in its module, so a run is "
          "reproducible regardless of a library's current default.",
      size=12, color=MUTED, first=True, space_after=0, line=1.3)


# --- 6. The prototype --------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "06", "THE PROTOTYPE", "A navigable decision tool, not a report dump", 6)
_placeholder(s, M, y, Inches(7.15), Inches(4.15),
             "PASTE SCREENSHOT\n\nApp — Reader language view\n(word cloud + entity chart)\n\n"
             "or a 2-up: Overview + the review-lens filter mid-change")

tf = _txbox(s, Inches(8.15), y, Inches(4.6), Inches(4.4))
_para(tf, "FOUR VIEWS, ONE PERSISTENT HEADER", size=10, color=LEATHER, bold=True, first=True, space_after=9)
_bullets(tf, [
    ("Overview", " — the bookseller's brief + aspect sentiment"),
    ("Reader language", " — word cloud, ranked KeyBERT phrases, TF-IDF vs KeyBERT, people & places"),
    ("Review voices", " — real quotations by aspect, star distribution"),
    ("Model quality", " — accuracy, macro-F1 vs baseline, confusion matrix"),
], size=12.5, space_after=7, line=1.22)
_para(tf, "THE REVIEW LENS", size=10, color=LEATHER, bold=True, space_before=10, space_after=7)
_para(tf, "Filter every analysis to 1–2 / 3 / 4–5 star reviews. Aspects, themes, entities and quotes all "
          "re-compute — TF-IDF is genuinely refit across all six books — while whole-book KPIs stay fixed "
          "as a stable reference.", size=12.5, color=BODY, line=1.25, space_after=8)
_para(tf, "No live API calls: the brief is pre-generated offline, so the app opens instantly and works offline.",
      size=12, color=OLIVE, bold=True, line=1.25, space_after=0)


# --- 7. LLM integration ------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "07", "LLM INTEGRATION — THE DECISION LAYER", "The LLM narrates. Python decides.", 7)
tf = _txbox(s, M, y, Inches(6.45), Inches(4.3))
_bullets(tf, [
    ("build_book_context()", " computes the strongest/weakest aspect — and whether the weakest is genuinely negative or merely least-praised — then hands the LLM already-true sentences to turn into a 120–180 word brief."),
    ("calculate_stock_verdict() is a pure function:", " rating, volume, net sentiment, dispersion (σ) and negative-aspect count in; one of five fixed verdicts out. No model in the loop."),
    ("An evidence floor (≥15 tagged sentences)", " applies to both the brief and the chart — so they can never contradict each other."),
    ("A deterministic fallback brief", " covers any title the LLM step hasn't generated — a bookseller never sees a raw error."),
], first=True, size=13.5, space_after=9)

rows = [
    ["Title", "Rating", "σ", "Sentiment", "Verdict"],
    ["Harry Potter", "4.69", "0.77", "+78", "Feature prominently"],
    ["Wonderful Wizard of Oz", "4.53", "0.85", "+83", "Feature prominently"],
    ["Narnia", "4.61", "0.82", "+71", "Feature prominently"],
    ["Lord of the Rings", "4.56", "1.00", "+69", "Stock confidently"],
    ["Alice in Wonderland", "4.23", "1.10", "+66", "Stock confidently"],
    ["A Feast for Crows", "3.36", "1.39", "+5", "Monitor reader response"],
]
_table(s, Inches(7.35), y + Inches(0.1), Inches(5.4), rows,
       col_w=[Inches(1.72), Inches(0.72), Inches(0.62), Inches(0.92), Inches(1.42)],
       row_h=Inches(0.40), size=10.5, highlight_row=6, right_align_cols=(1, 2, 3))
tf = _txbox(s, Inches(7.35), y + Inches(3.05), Inches(5.4), Inches(0.7))
_para(tf, "Three distinct verdicts across six books — and the one title the numbers flag is the one the "
          "review text independently flags too.", size=11.5, color=MUTED, first=True, space_after=0, line=1.3)


# --- 8. Key results ----------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "08", "KEY RESULTS & INTERPRETATION",
            "Pacing splits the shelf — and one title splits from the rest", 8)
_pic(s, "slide8_aspect_heatmap.png", M, y - Inches(0.02), Inches(8.05))

tf = _txbox(s, Inches(9.05), y + Inches(0.05), Inches(3.7), Inches(4.4))
_bullets(tf, [
    ("Pacing is the only aspect that flips sign", " across the shelf: +53 for Harry Potter, −16 for LOTR, −23 for A Feast for Crows. A corpus-wide average would report ≈ −3 and hide this entirely."),
    ("A Feast for Crows is negative on three of four aspects", " — the only title where the text corroborates the low rating and high disagreement. That is why it alone gets “Monitor reader response.”"),
    ("Only ~19% of sentences name a specific aspect", "; the rest is general praise."),
    ("74% of reviews read positive overall", " — expected for well-loved classics."),
], first=True, size=12, space_after=9, line=1.2)
_para(tf, "Edition and price are excluded by design: reviews span many editions, and a bookshop sets its own price.",
      size=11, color=MUTED, italic=True, space_before=4, space_after=0, line=1.25)


# --- 9. Limitations ----------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "09", "LIMITATIONS & IMPROVEMENTS", "Named boundaries, not hidden ones", 9)
colw = Inches(6.0)
tf = _txbox(s, M, y, colw, Inches(4.2))
_para(tf, "DATA", size=11, color=LEATHER, bold=True, first=True, space_after=9)
_bullets(tf, [
    ("Proxy data:", " Amazon reviews stand in for reader sentiment, not real bookshop demand."),
    ("Uneven volume:", " Harry Potter 3,664 vs Narnia 374 (~10×) — per-book reports aren't equally robust."),
    ("Concentrated disagreement:", " 5 of 6 titles skew positive; nearly all mixed-opinion material sits in one book."),
    ("Dataset ends 2013", " — A Feast for Crows must be labelled book 4, not “the Game of Thrones series.”"),
], size=12.5, space_after=8, line=1.2)

tf = _txbox(s, Inches(7.0), y, Inches(5.75), Inches(4.2))
_para(tf, "METHOD", size=11, color=LEATHER, bold=True, first=True, space_after=9)
_bullets(tf, [
    ("TF-IDF barely bites", " with only 6 documents — generic words (go, think, find) survive filtering. Shown honestly as a baseline, never used for decisions."),
    ("Star ratings are a proxy label,", " not gold truth — a 5-star review can contain negative sentences, so evaluation disagreement isn't purely model error."),
    ("Rule-based aspect tagging", " can miss sarcasm and mixed sentences (“great plot, terrible ending”)."),
    ("Evaluation covers whole-review sentiment only", " — aspects, keywords and entities aren't scored against ground truth."),
    ("spaCy has no “fictional character” label", " — Hogwarts and Hagrid inherit imperfect PERSON/GPE/ORG tags."),
], size=12.5, space_after=8, line=1.2)

# Raised: this line wraps to two lines and previously ran into the footer.
_rule(s, H - Inches(1.42))
tf = _txbox(s, M, H - Inches(1.26), W - 2 * M, Inches(0.62))
_para(tf, "Next: more titles · richer metadata · sarcasm-aware sentiment · an evaluation harness covering "
          "aspects, keywords and entities — not only overall sentiment.",
      size=12.5, color=BODY, bold=True, first=True, space_after=0, line=1.25)


# --- 10. Conclusion ----------------------------------------------------
s = prs.slides.add_slide(blank); _bg(s)
y = _header(s, "10", "CONCLUSION", "From messy review text to a business-facing verdict", 10)
tf = _txbox(s, M, y, Inches(7.4), Inches(3.3))
_bullets(tf, [
    ("An end-to-end NLP pipeline:", " acquisition → processing → representation → NER / keyphrases / sentiment → evaluation → a deterministic, LLM-narrated stocking verdict."),
    ("Design choices mattered as much as model choices", " — the rejected statistical title selection, the deliberate exclusion of price and edition, and the evidence floor that keeps chart and brief consistent."),
    ("Evaluated, not just demoed:", " macro-F1 0.548 vs a 0.301 majority baseline."),
    ("The LLM enhances, never replaces, the pipeline", " — it writes prose over facts Python has already decided."),
], first=True, size=14, space_after=10)

_card(s, Inches(8.15), y + Inches(0.15), Inches(4.6), Inches(1.5), accent=OLIVE)
tf = _txbox(s, Inches(8.42), y + Inches(0.38), Inches(4.15), Inches(1.1))
_para(tf, "“Strong on plot and prose — but pacing divides readers. Hand-sell to fantasy readers who like a slow build.”",
      size=13.5, color=BODY, font=DISPLAY, italic=True, first=True, space_after=0, line=1.3)

_rule(s, Inches(5.35))
tf = _txbox(s, M, Inches(5.52), W - 2 * M, Inches(1.2))
for lead, val in [
    ("Live prototype   ", "https://book-reviews-intelligence-embaai2.streamlit.app/"),
    ("Video (3 min)   ", "<< ADD LINK — REQUIRED BY THE BRIEF >>"),
]:
    p = tf.add_paragraph()
    p.space_after = Pt(6)
    r1 = p.add_run(); r1.text = lead
    r1.font.size = Pt(11); r1.font.color.rgb = LEATHER; r1.font.name = SANS; r1.font.bold = True
    r2 = p.add_run(); r2.text = val
    r2.font.size = Pt(12); r2.font.name = SANS
    r2.font.color.rgb = TERRA if "ADD LINK" in val else BODY
    r2.font.bold = "ADD LINK" in val
_para(tf, "Chetan Bissessur  ·  Joana Button  ·  João Araújo  ·  Mafalda Costa",
      size=12, color=MUTED, space_before=8, space_after=0)


prs.save(OUT)
print(f"wrote {OUT}")
print(f"  {len(prs.slides.__iter__.__self__._sldIdLst)} slides")
