# Sentiment Analysis Results — Summary

## What the results show

Most reviews are **positive overall** — about 3 in 4 reviews come across as positive when you look at the whole review. That tracks, since these are well-loved classic books, not a mix of good and bad titles.

When you look at *specific things* people mention — plot, characters, writing style, pacing, price, and physical book quality — you get a smaller, more focused picture: only about **1 in 5 sentences** actually talk about one of those specific things. The rest is general praise or complaint that doesn't zoom in on anything in particular. That's worth mentioning as a limitation, but it's not a problem — it just means the aspect-level findings below are based on a smaller, more targeted slice of the reviews.

## The most interesting pattern

- **Pacing is where readers complain the most.** When someone brings up pacing, it's negative more often than any other topic.
- **Price is where readers are happiest.** When people talk about value for money, it skews positive more than any other topic.

That contrast — readers being forgiving on price but unforgiving on pacing — is a genuinely interesting, presentable finding.

## Sentence examples worth using on slides

**On pacing (negative):**
> "It was just so slow and I literally had to re-read some pages several times just because I could not get into it."

**On characters (positive):**
> "Harry Potter is a great character and the book was fantastic."

## How the code works

The code does two things, one after the other:

1. **Figures out what each sentence is about.** Every review gets split into individual sentences. Each sentence is checked against a list of keywords for six topics — plot, characters, writing style, pacing, price, and physical book quality (e.g. the word "paperback" or "pages falling apart" points to physical quality; "expensive" or "worth it" points to price). If a sentence doesn't match any of these keyword lists, it's labelled "other."

2. **Figures out how positive or negative each sentence is.** Every sentence that got a topic label is fed into a pre-trained AI language model that reads text and returns whether it sounds positive, negative, or neutral — along with how confident it is in that judgment. This is done once per sentence per topic, plus one extra check on the review as a whole, to get an "overall" feeling for the review in addition to the topic-by-topic breakdown.

The end result is two tables: one saying which sentences are about which topics, and one saying how positive or negative each of those topic-tagged sentences (and each whole review) is.
