**Text Processing**

**Natural Language Processing - Study Guide**

_Based on the lecture by Ricardo Campos_

**Learning objective**

At the end of this presentation, the student should be able to describe the typical steps of an NLP pre-processing pipeline and understand how they relate to each other.

**Contents**

[1\. The Big Picture: Where Text Processing Fits 1](#_Toc235124605)

[The NLP Workflow 1](#_Toc235124606)

[The Text Processing Pipeline 1](#_Toc235124607)

[2\. Text Cleaning 1](#_Toc235124608)

[Introduction 1](#_Toc235124609)

[The Cleaning Steps 1](#_Toc235124610)

[Special Case: Twitter 1](#_Toc235124611)

[3\. Text Segmentation - Sentence Splitting 1](#_Toc235124612)

[4\. Tokenization 1](#_Toc235124613)

[Introduction 1](#_Toc235124614)

[Word-Based Tokenization 1](#_Toc235124615)

[Character-Based Tokenization 1](#_Toc235124616)

[Subword-Based Tokenization 1](#_Toc235124617)

[Overview: Trade-offs Between Methods 1](#_Toc235124618)

[5\. Normalization 1](#_Toc235124619)

[Introduction 1](#_Toc235124620)

[The Normalization Steps 1](#_Toc235124621)

# 1\. The Big Picture: Where Text Processing Fits

## The NLP Workflow

Text processing is one stage inside a larger end-to-end NLP workflow. The full workflow runs through the following stages:

- Data Acquisition - gathering unstructured and structured data.
- Text Processing - text cleaning, sentence splitting, tokenization, normalization.
- Text Representation - feature engineering: Bag-of-Words, TF.IDF, Word Embeddings.
- Neural NLP - Deep Learning, Transformers, LLMs, GPT.
- NLP Tasks - Classification, Q&A, Translation, Summarization.
- Evaluation - Metrics: F1-Score, Precision, Recall.

## The Text Processing Pipeline

Within text processing, raw text is turned into pre-processed text by passing through four steps in order:

**Raw text → Text Cleaning → Sentence Splitting → Tokenization → Normalization → Pre-Processed text**

_This guide covers each of these steps in turn, plus the pipeline itself._

# 2\. Text Cleaning

## Introduction

Clean text is human language rearranged into a format that machine models can understand. Text cleaning can be performed using simple Python code that eliminates stopwords, removes unicode words, and simplifies complex words to their root form.

Cleaning of data depends on the type of data and if the data is textual then it is more vital to clean the data. However, the steps of processing the textual data depend on the use cases. For example, in sentiment analysis, we don't need to remove emojis or emoticons from the text as they convey the sentiment of the text.

_Suppose you get the following text:_

**Input:** \\nCrimeia Fonte: SIC Foto do dia \\xa0 \\xa0 \\xa0 \\xa0 \\xa0 \\xa0 \\xa0 Eleições na Índia

**Note:** What you need to perform here is the removal of "\\n" and of Unicode errors (lowercasing would be an option too).

**Output:** Crimeia Fonte: SIC Foto do dia Eleições na Índia

## The Cleaning Steps

A text-cleaning stage may include any of the following steps:

- HTML Removal
- Extra newlines removal
- Accented chars removal
- Unicode errors removal
- URLs, Emails, Phone Numbers, Numbers; Currency_Symbols; Punctuation removal
- Special Chars removal
- Roman numerals removal
- Contractions removal
- Emojis removal

### HTML Removal

HTML Stripping is the process of removing HTML tags, thus converting an HTML string into a plain text string.

_Suppose you get the following text:_

**Input:** "&lt;title&gt;Centro de Computação Científica&lt;/title&gt;"

**Output:** 'Centro de Computação Científica'

**Tool:** To extract text from HTML we can make use of the beautiful soup library.

### Extra Newlines Removal

This step enables to remove multiple line breaks.

_Suppose you get the following text:_

**Input:** \\n\\n\\n\\n\\nCentro de Computação Científica

**Output:** 'Centro de Computação Científica'

**Tool:** To remove extra new lines we make use of the clean text library.

### Accented Chars Removal

This step enables to remove accented chars.

_Suppose you get the following text:_

**Input:** Sómě Áccěntěd těxt

**Output:** Some Accented text'

**Tool:** To remove accented chars we make use of the clean text library.

### Unicode Errors Removal

This step enables to remove Unicode errors.

_Suppose you get the following text:_

**Input:** \\nCrimeia Fonte: SIC Foto do dia \\xa0 \\xa0 \\xa0 \\xa0 \\xa0 \\xa0 \\xa0 Eleições na Índia

**Output:** Crimeia Fonte: SIC Foto do dia Eleições na Índia

**Tool:** To remove Unicode errors we make use of the clean text library.

### URLs, Emails, Phone Numbers, Punctuation Removal

This step enables to remove urls, emails, phone numbers, numbers, currency symbols, punctuation - or to replace them with a tag.

_Suppose you get the following text:_

**Input:** <http://www.google.pt> ; <mail@sapo.pt> ; +35196432324 ; 123 ; 1234€ ;

**Output:** &lt;URL&gt; &lt;EMAIL&gt; +&lt;PHONE&gt; &lt;NUMBER&gt; &lt;NUMBER&gt;&lt;CUR&gt;

**Tool:** To remove these items we make use of the clean text library.

### Special Chars Removal

This step enables to remove special chars.

_Suppose you get the following text:_

**Input:** Ł˛%ºŒªºfifl

**Output:** (the special characters are stripped out)

Special chars can be removed by regular expressions. In Python, one can also make use of the maketrans methods (a static method that creates a one-to-one mapping of a character to its translation/replacement).

### Roman Numerals Removal

This step enables to remove roman numerals.

_Suppose you get the following text:_

**Input:** I.I.I. Portugal;

**Output:** Portugal

**Tool:** To remove these items we make use of regular expressions.

### Contractions Removal

This step enables to remove English contractions.

_Suppose you get the following text:_

**Input:** Y'all can't expand contractions I'd think

**Output:** You all cannot expand contractions I would think

**Tool:** To remove English contractions we make use of the contractions library.

### Emojis Removal

This step enables to remove emojis or to replace them with a tag.

_Suppose you get the following text:_

**Input:** \[emoji\] \[emoji\] me, se

**Output:** me, se

**Tool:** To remove emojis we make use of the clean text library. However, to replace them with a tag we use the demoji library.

## Special Case: Twitter

Tweets are one of the most common forms of communication by these days. Pre-processing a tweet, however, involves some specific steps due to the nature of the text itself. A tweet may have not only emojis, but also hashtags, user identification, etc.

_Suppose you get the following text:_

**Input:** RT Preprocessor is #awesome \[emoji\] <https://github.com/s/preprocessor> :) @TwitterSupport 1994!

**Output:** Preprocessor is !

**Tool:** To pre-process tweets we make use of the tweet-processor library.

# 3\. Text Segmentation - Sentence Splitting

Coding a Sentence Segmentation model can be as simple as splitting apart sentences whenever you see a punctuation mark. In English and some other languages, we can split apart the sentences whenever we see a punctuation mark.

However, even in English, this problem is not trivial due to the use of the full stop character for abbreviations (e.g., Mr. Smith). Thus, modern NLP pipelines often use more complex techniques. In many cases, we use libraries to do that job for us, so don't worry too much for the details for now.

_Suppose you get the following text:_

**Input:** Mr. Smith is computer scientist. He lives in London.

**Output:** \[Mr. Smith is computer scientist.; He lives in London.\]

**Tool:** To proceed with sentence segmentation we make use of the nltk and of spacy library.

# 4\. Tokenization

## Introduction

Text processing a document implies scanning a document and transforming it into a "bag of words".

In computer science, this process is known as tokenization (aka lexical parsing), the process of segmenting running text into words (a delimited string of characters). In essence, it's the task of cutting a text into pieces called tokens.

_"Tokenization is the process of breaking a stream of text up into words, phrases, symbols, or other meaningful elements called tokens." (Wikipedia)_

The reason tokenization matters so much in NLP and ML is because computers do not understand human language like we do.

For a computer to process text, it needs to convert that text into numerical representations that it can understand and manipulate. Each unique token in the text is assigned a unique numerical identifier.

Thus, the process of tokenization transforms a string of human-readable text into a sequence of machine-readable numbers.

A token is typically not a word; it could be a smaller unit, like a character or a part of a word, or a larger one like a whole phrase.

**Rule of thumb:** one token generally corresponds to ~4 characters of text for common English text. This translates to roughly ¾ of a word (so 100 tokens ~= 75 words).

## Word-Based Tokenization

Each word gets assigned an ID, starting from 0 and going up to the size of the vocabulary. The model uses these IDs to identify each word.

This mapping allows LLMs to process and manipulate text data as numerical sequences, enabling efficient computation and modeling.

The first type of tokenizer that comes to one's mind is word-based. It's generally very easy to set up and use with only a few rules, and it often yields decent results.

There are different ways to split the text. For example, we could use whitespace to tokenize the text into words:

**Whitespace:** \[ Let's \] \[ do \] \[ Tokenization! \]

**With punctuation rules:** \[ Let \] \[ 's \] \[ do \] \[ Tokenization \] \[ ! \]

However, if we want to completely cover a language with a word-based tokenizer, we'll need to have an identifier for each word in the language, which will generate a huge amount of tokens. For example, there are over 500,000 words in the English language.

Furthermore, words like "dog" are represented differently from words like "dogs".

We will also need a custom token to represent words that are not in our vocabulary. This is known as the "unknown" token, often represented as "\[UNK\]" or "&lt;unk&gt;".

It's generally a bad sign if you see that the tokenizer is producing a lot of these tokens, as it wasn't able to retrieve a sensible representation of a word and you're losing information along the way.

Finally, Chinese and Japanese have no spaces between words. Arabic (or Hebrew) is basically written right to left, but with certain items like numbers written left to right.

### N-grams

N-grams appear as an alternative particularly useful (before neural models like BERT or GPT took over) in traditional NLP pipelines.

_"n-gram is a contiguous sequence of n items from a given sequence of text (…)" (Wikipedia)_

They are typically used in statistical models like Naive Bayes, Logistic Regression, or SVMs.

Including n-grams helps capture context like "not good" (a bigram that conveys a negative meaning that individual words miss).

- Unigrams = individual tokens (words).
- Bigrams, trigrams, etc. = sequences of 2, 3, or more consecutive tokens.

## Character-Based Tokenization

One way to reduce the amount of unknown tokens is to go one level deeper, using a character-based tokenizer. This has two primary benefits:

- The vocabulary is much smaller.
- There are much fewer out-of-vocabulary (unknown) tokens, since every word can be built from characters.

This approach isn't perfect either. Since the representation is now based on characters rather than words, one could argue that, intuitively, it's less meaningful: each character doesn't mean a lot on its own, whereas that is the case with words.

However, this again differs according to the language; in Chinese, for example, each character carries more information than a character in a Latin language.

Another thing to consider is that we'll end up with a very large amount of tokens to be processed by our model: whereas a word would only be a single token with a word-based tokenizer.

## Subword-Based Tokenization

Subword tokenization algorithms rely on the principle that frequently used words should not be split into smaller subwords, but rare words should be decomposed into meaningful subwords.

For instance, "annoyingly" might be considered a rare word and could be decomposed into "annoying" and "ly", which are both likely to appear more frequently as standalone subwords.

These subwords end up providing a lot of semantic meaning: for instance, "tokenization" was split into "token" and "ization".

_Example:_

**Split:** \[ Let's &lt;/w&gt; \] \[ Do&lt;/w&gt; \] \[ token \] \[ ization&lt;/w&gt; \] \[ !&lt;/w&gt; \]

It is a solution between word and character-based tokenization. However, it introduces the challenge of correctly interpreting the meaning of subword tokens in the context of the whole sentence.

The main idea is to solve the issues faced by word-based tokenization (very large vocabulary size, large number of OOV tokens, and different meaning of very similar words) and character-based tokenization (very long sequences and less meaningful individual tokens).

Unsurprisingly, there are many more techniques out there. To name a few:

- Byte-level BPE, as used in GPT-2.
- WordPiece, as used in BERT.
- SentencePiece or Unigram, as used in several multilingual models.

The number of tokens used for the same sentence can vary up to 15 times between languages. For instance, Portuguese closely matches English in the efficiency of the GPT-4 tokenizer, yet it still requires approximately 50% more tokens to convey the same content.

_Illustration (GPT-4 tokenizer):_

**English:** "I took my dog to the park to play" - 7 tokens

**Vietnamese:** "Tôi đưa con chó của tôi đến công viên" - 16 tokens

## Overview: Trade-offs Between Methods

The choice of tokenization technique involves trade-offs between granularity and semantic understanding.

| **Method**                          | **Pros**                                                      | **Cons**                                                |
| ----------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------- |
| Word-level                          | Simple; Interpretable                                         | Risk of OOV; Does not leverage knowledge of root        |
| Subword-level (e.g. WordPiece, BPE) | Leverages common prefixes and suffixes; Learned from the data | Risk of OOV, though less than word-level                |
| Character-level                     | Small chance of OOV; Robust to casing and misspellings        | Makes computations slower; Embeddings not interpretable |

# 5\. Normalization

## Introduction

Text normalization is a pre-processing step aimed at improving the quality of the text and making it suitable for machines to process.

When we normalize text, we attempt to reduce its randomness, bringing it closer to a predefined "standard". This helps us to reduce the amount of different information that the computer has to deal with, and therefore improves efficiency.

**Examples:** U.S.A. becomes USA; Product, product and products become product; naïve becomes naive; \$400 becomes 400 dollars; +7 (800) 123 1231 becomes 0078001231231; 25 June 2015 and 25/6/15 become 2015-06-25; and so on.

## The Normalization Steps

Much of these steps can be done by using text cleaning procedures. Others involve a few different steps as is the case of:

- Lowercasing
- Stemming
- Lemmatization
- Synonyms

### Case Folding (Lowercasing)

Reduce all letters to lower case. It means standardizing capitalization so that machine models don't group capitalized words (CAT) as different from their lowercase counterparts (cat).

_Suppose you get the following text:_

**Input:** CAT

**Output:** cat

**Tool:** To remove these items we make use of the clean text library.

### Stopwords Removal

- Language is rich and varied, but predictable;
- Some words will occur much more frequently than others;
- The significance of a word depends on its frequency in the document;
- Some frequent words will be common in the description of an event, but others will be characteristic of that event;

With a stop list, you exclude from the dictionary the commonest words. Intuition: They have little semantic content: determiners (the, a), prepositions (on, above), conjunction (and, but).

_The commonest words dominate frequency counts. In the example below (Gerard Salton Wikipedia page), the top ranks are almost entirely stopwords:_

| **rank** | **term**    | **freq.** | **rank** | **term**  | **freq.** |
| -------- | ----------- | --------- | -------- | --------- | --------- |
| 1        | the         | 34        | 11       | as        | 9         |
| 2        | of          | 29        | 12       | he        | 9         |
| 3        | a           | 20        | 13       | vector    | 8         |
| 4        | in          | 20        | 14       | an        | 8         |
| 5        | and         | 19        | 15       | s         | 7         |
| 6        | salton      | 18        | 16       | term      | 7         |
| 7        | model       | 15        | 17       | for       | 7         |
| 8        | was         | 12        | 18       | automatic | 7         |
| 9        | information | 11        | 19       | paper     | 6         |
| 10       | retrieval   | 10        | 20       | gerard    | 6         |

_Once the commonest (stopword) terms are excluded, the content-bearing terms rise to the top:_

| **rank** | **term**    | **freq.** | **rank** | **term**  | **freq.** |
| -------- | ----------- | --------- | -------- | --------- | --------- |
| 1        | salton      | 18        | 11       | paper     | 6         |
| 2        | model       | 15        | 12       | document  | 6         |
| 3        | information | 11        | 13       | acm       | 6         |
| 4        | retrieval   | 10        | 14       | 1975      | 4         |
| 5        | vector      | 8         | 15       | frequency | 4         |
| 6        | s           | 7         | 16       | science   | 4         |
| 7        | term        | 7         | 17       | cornell   | 4         |
| 8        | automatic   | 7         | 18       | award     | 3         |
| 9        | gerard      | 6         | 19       | 0         | 3         |
| 10       | space       | 6         | 20       | 8         | 3         |

There are a lot of them (they are unimportant because they are frequent in every document). The same pattern appears in a large corpus:

| **rank** | **term** | **frequency** | **rank** | **term**  | **frequency** |
| -------- | -------- | ------------- | -------- | --------- | ------------- |
| 1        | the      | 1586358       | 11       | year      | 250151        |
| 2        | a        | 854437        | 12       | he        | 242508        |
| 3        | and      | 822091        | 13       | movie     | 241551        |
| 4        | to       | 804137        | 14       | her       | 240448        |
| 5        | of       | 657059        | 15       | artist    | 236286        |
| 6        | in       | 472059        | 16       | character | 234754        |
| 7        | is       | 395968        | 17       | cast      | 234202        |
| 8        | i        | 390282        | 18       | plot      | 234189        |
| 9        | his      | 328877        | 19       | for       | 207319        |
| 10       | with     | 253153        | 20       | that      | 197723        |

_(IMDB Corpus term-frequencies.)_

Using a stop list significantly reduces the number of postings that a system has to store; but turns your solution into language dependent (language needs to be detected). The effect on vocabulary and index size (Reuters-RCV1):

| **Reuters-RCV1** | **Vocabulary (number)** | **Vocab %** | **Index (number)** | **Index %** |
| ---------------- | ----------------------- | ----------- | ------------------ | ----------- |
| unfiltered       | 484,494                 |             | 197,879,290        |             |
| no numbers       | 473,723                 | \-2%        | 179,158,204        | \-9%        |
| case folding     | 391,523                 | \-19%       | 179,158,204        | \-9%        |
| 30 stop words    | 391,493                 | \-19%       | 121,857,825        | \-38%       |
| 150 stop words   | 391,373                 | \-19%       | 94,516,599         | \-52%       |

Stop word elimination used to be standard in older IR systems (the earliest systems used stopword lists of 200-300 terms). BUT!!

But the trend is away from doing this: good compression techniques mean the space for including stopwords in a system is very small - so removing them is not a big deal. You need them for:

- Phrase queries: "King of Denmark"
- Various song/books titles, etc.: "Let it be", "To be or not to be"
- Relational queries: "flights to London" vrs "flight from London"

Thus, web search engines generally do not use stop lists (results are better when using them). Use compression techniques and (possibly) ignore them at query-time if they seem unimportant.

_Suppose you get the following text:_

**Input:** The, and, if are stopwords, computer is Not

**Output:** , , stopwords , computer

**Tool:** To remove stopwords we make use of the nltk library.

### Stemming

The goal of normalization techniques like stemming and lemmatization ((language dependent solutions)) is to reduce inflectional forms and sometimes derivationally related forms of a word to a common base form.

Stemming is the process of reducing the words to their word stem or root form. The objective of stemming is to reduce related words to the same stem even if the stem is not a dictionary word. For example, jumps, jumped, jumping word reduce to a common word "jump".

Applied to reduce grammatically related words to the same form so they will match. Its effect on top of the previous steps (Reuters-RCV1):

| **Reuters-RCV1** | **Vocabulary (number)** | **Vocab %** | **Index (number)** | **Index %** |
| ---------------- | ----------------------- | ----------- | ------------------ | ----------- |
| unfiltered       | 484,494                 |             | 197,879,290        |             |
| no numbers       | 473,723                 | \-2%        | 179,158,204        | \-9%        |
| case folding     | 391,523                 | \-19%       | 179,158,204        | \-9%        |
| 30 stop words    | 391,493                 | \-19%       | 121,857,825        | \-38%       |
| 150 stop words   | 391,373                 | \-19%       | 94,516,599         | \-52%       |
| stemming         | 322,383                 | \-33%       | 94,516,599         | \-52%       |

Helps many applications like classifying or clustering text, and even in information retrieval. Search engines make use of such techniques extensively to give better and more accurate results irrespective of the word form.

The word-stem contains the important 'semantics'…but it is a language-dependent solution.

The Porter algorithm is the most widely used for stemming English (<www.tartarus.org/~martin/PorterStemmer>). A note on stemmer comparison: on the sample text "Such an analysis can reveal features that are not easily visible from the variations in the individual genes and can lead to a picture of expression that is more biologically transparent and accessible to interpretation", different stemmers (Porter's, Lovins's, Paice's) each reduce the words to slightly different truncated forms.

Example rules:

| **Rule**   | **Example**       |
| ---------- | ----------------- |
| SSESS → SS | caresses → caress |
| IES → I    | ponies → poni     |
| SS → SS    | caress → caress   |
| S →        | cats → cat        |

What happened here? Words have been reduced, but some of them not to a real English word. Stemming refers to a crude heuristic process that chops off the ends of words in the hope of achieving this goal correctly most of the time. The result? Stemming a word or sentence may result in words that are not actual words.

This happens because there are mainly two errors in stemming:

- **Over-stemming**: where a much larger part of a word is chopped off than what is required, which in turn leads to words being reduced to the same root word or stem incorrectly when they should have been reduced to more stem words. For example, the words "university" and "universe" that get reduced to "univers".
- **Under-stemming**: occurs when two or more words could be wrongly reduced to more than one root word when they actually should be reduced to the same root word. For example, the words "data" and "datum" that get reduced to "dat" and "datu" respectively (instead of the same stem "dat").

To apply stemming we make use of the nltk library. In particular, we make use of the snowball stemmer, an improved version of the porter algorithm.

### Lemmatization

Lemmatization is very similar to stemming, where we remove word affixes to get to the base form of a word. However, the base form in this case is known as the root word, but not the root stem. The difference being that the root word is always a lexicographically correct word (present in the dictionary), but the root stem may not be so. Thus, root word, also known as the lemma, will always be present in the dictionary.

_Examples:_

**studying, study, studies, studied:** → study

**good, better:** → good

**cats, cat, kitty:** → cat

To apply lemmatization we make use of the nltk library.

### Lemmatization vs Stemming

- Stemming reduces word-forms to stems in order to reduce size, whereas lemmatization reduces the word-forms to linguistically valid lemmas. For example, the stem of the word 'happy' is 'happi', but its lemma is 'happy', which is linguistically valid.
- Lemmatization is usually more sophisticated and requires some sort of lexica. Stemming, on the other hand, can be achieved with simple rule-based approaches.
- A stemmer operates on a single word without knowledge of the context, and cannot discriminate between words which have similar/different meanings depending on part of speech. For example, the word 'better' has 'good' as its lemma. This link is missed by stemming, as it shows 'bet' as the stem.