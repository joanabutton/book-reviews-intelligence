**NLP EXAM - STUDY GUIDE**

**Text Representation**

_Natural Language Processing · Bag-of-Words & Word Embeddings_

# Learning Objectives

**What you should be able to do**

At the end of this presentation, the student should know the main text representation structures.

# What This Class Covers

Introduction to text representation. Two topics are studied:

- **Bag-of-Words**
- **Word Embeddings**

# Where This Fits: The NLP Workflow

Text Representation is one stage of the wider NLP workflow. The full pipeline runs as follows:

| **Stage**                                 | **What it involves**                                              |
| ----------------------------------------- | ----------------------------------------------------------------- |
| Data Acquisition                          | Unstructured and Structured Data                                  |
| Text Processing                           | Text Cleaning · sentence splitting · tokenization · normalization |
| Text Representation (Feature Engineering) | Bag-of-Words · TF.IDF · Word Embeddings                           |
| Neural NLP (Deep Learning)                | Transformers · LLMs · GPT                                         |
| NLP Tasks                                 | Classification · Q&A · Translation · Summarization                |
| Evaluation                                | Metrics: F1-Score · Precision · Recall                            |

# How Do Machines Understand Text?

## Text2Machines

Text is not naturally understandable to machines.

It needs to be transformed into a numerical form.

## Tokens: Breaking Text into Pieces

- Text is split into smaller units (tokens).
- Tokens can be words, subwords, or characters.

# Part 1 - Bag-of-Words Model

## Overview: Why We Need It

A problem with modeling text is that it is messy, and techniques like Information Retrieval or Machine Learning algorithms prefer well defined fixed-length inputs, specifically, vectors of numbers (which are directly converted from raw text).

A popular and simple method to represent text data is called bag-of-words.

## What Bag-of-Words Does

Bag-of-words representation, as the name suggests intuitively, puts words in a "bag" & computes frequency of occurrence of each word.

It involves two things:

- A vocabulary of known words.
- A measure of the presence of known words.

## Order Is Discarded

It is called a "bag" of words, because any information about the order or structure of words in the document is discarded. The model is only concerned with whether known words occur in the document, not where in the document. That is, it does not take into account the word order or lexical information for text representation.

**Core intuition - d**ocuments having similar words are similar irrespective of the word positioning.

**Example - same words, different order, same vector**

D1: "The child makes the dog happy" → the: 2, dog: 1, makes: 1, child: 1, happy: 1

D2: "The dog makes the child happy" → the: 2, child: 1, makes: 1, dog: 1, happy: 1

| **Doc** | **child** | **dog** | **happy** | **makes** | **the** | **BoW Vector** |
| ------- | --------- | ------- | --------- | --------- | ------- | -------------- |
| D1      | 1         | 1       | 1         | 1         | 2       | \[1,1,1,1,2\]  |
| D2      | 1         | 1       | 1         | 1         | 2       | \[1,1,1,1,2\]  |

## Documents as Vectors

The essence of BoW lies in creating a vocabulary from the entire corpus and representing each document as a vector, where each feature is a word (term) and the feature's value is a term weight.

**Document-Term Matrix (DTM)**

Conceptually, each document can be viewed as a document-term matrix (or DTM): a two-dimensional array with rows (representing documents) and columns (representing terms of the collection vocabulary).

**Example - a document-term matrix**

doc1: "Two for tea and tea for two"

doc2: "Tea for me and tea for you"

doc3: "You for me and me for you"

| **Document** | **two** | **tea** | **me** | **you** |
| ------------ | ------- | ------- | ------ | ------- |
| doc1         | 2       | 2       | 0      | 0       |
| doc2         | 0       | 2       | 1      | 1       |
| doc3         | 0       | 0       | 2      | 2       |

The entire document is thus a feature vector, and each feature vector corresponds to a point in a vector space.

- The model for this vector space is such that there is an axis for every term in the vocabulary, and so the vector space is V-dimensional, where V is the size of the vocabulary.
- The vector of each document or query should then conceptually also be V-dimensional with a feature (weight) for every vocabulary term.

## Term Weighting Approaches

Essentially, we can consider 3 term weighting approaches:

| **Approach**                                         | **What the value means**                                                        |
| ---------------------------------------------------- | ------------------------------------------------------------------------------- |
| Binary Term Occurrences                              | 1 indicates the term occurred in the document, and 0 indicates that it did not. |
| Term Frequency (TF)                                  | Indicates how many times the term occurred in the document.                     |
| Term Frequency · Inverse Document Frequency (TF.IDF) | A small floating-point number, e.g. like 0.23.                                  |

## Term Weighting - Binary (in detail)

Terms either appear or they don't; no frequency information used.

- 0 - the term does not appear in the document.
- 1 - the term appears in the document.

**Example - binary weighting**

| **Docs**          | **dog** | **man** | **bite** | **Vector** |
| ----------------- | ------- | ------- | -------- | ---------- |
| D1 "dog bite man" | 1       | 1       | 1        | \[1,1,1\]  |
| D2 "dog bite"     | 1       | 0       | 1        | \[1,0,1\]  |
| D3 "man bite"     | 0       | 1       | 1        | \[0,1,1\]  |

**Why binary is handy**

This representation can be particularly useful, since the documents (and the query) can be viewed as simple bit strings. This allows for query operations to be performed using logical bit operations.

## Limitations of Bag-of-Words

The bag-of-words model is very simple to understand and implement. Nevertheless, it suffers from some shortcomings, such as:

**Meaning**

Discarding word order ignores the context, and in turn the meaning of words in the document (semantics). Context and meaning can offer a lot to the model - if modeled, they could tell the difference between the same words differently arranged ("this is interesting" vs "is this interesting"). Models of bag-of-words based on binary weights, TF or TF.IDF cannot solve, for example, the question of synonyms. A query involving the word "car" will therefore have zero similarity to a document that includes the word "vehicle".

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Vocabulary &amp; sparsity</strong></p><p>The vocabulary requires careful design, most specifically in order to manage the size, which impacts the sparsity of the document representations.</p><p>For any realistic sized corpus, the matrix will be too large to store:</p><ul><li>most documents only contain a handful of terms;</li><li>the majority of terms only occur in a handful of documents.</li></ul><p>Thus leading to a sparse matrix.</p></th></tr></tbody></table></div>

**Note - sparse vs dense matrix**

In numerical analysis and computer science, a sparse matrix (or sparse array) is a matrix in which most of the elements are zero. In contrast, a matrix that keeps almost nonzero elements is considered dense.

**Example - how big it gets**

Consider N = 1M documents each with 1K terms. ~6 bytes/term (6GB of data). Say there are m = 500K distinct terms among these - this leads to 500B matrix cells (a 500K × 1M matrix) of 0's and 1's.

# Part 2 - Word Embeddings

## The Promise & the Core Principle

Word embeddings promise to resolve or at least mitigate this issue, and are an essential part of most natural language processing tasks, making use of large datasets (e.g., Wikipedia) and the principle that a word is characterized by the words that accompany it, making use of the distribution hypothesis that establishes that words that frequently occur with the same words tend to be semantically similar.

**Distributional hypothesis, in plain words**

_"The meaning of a word can be inferred by the company it keeps."_

_"Show me your friends, and I'll tell who you are."_

## A Short Timeline

In 2013, a new text vectorizing method called embeddings took NLP by storm. An embedding technique called Word2vec was born, soon to be followed by GloVe, fastText and the transformers architecture.

| **Year** | **Technique**            | **Invented by**               | **Where** |
| -------- | ------------------------ | ----------------------------- | --------- |
| 2013     | word2vec                 | Thomas Mikolov                | Google    |
| 2014     | GloVe                    | Jeffrey Pennington            | Stanford  |
| 2016     | fastText                 | Piotr Bojanowski              | Facebook  |
| 2017     | Transformer architecture | Ashish Vaswani and colleagues | Google    |

## How Different Models Learn Meaning

Embeddings are learned during training by optimizing a task. Different models learn meaning in different ways:

| **Model** | **Task (how it learns)**                                                                          | **Example**                                                                         |
| --------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Word2Vec  | Predicting surrounding words from a given word (works by association). Learns from local context. | "teacher" → the, explains                                                           |
| BERT      | Predicts missing words in a sentence using full context (works by understanding).                 | "The teacher \[MASK\] the lesson" → explains                                        |
| CLIP      | Pairs images with matching captions and contrasts them with incorrect ones.                       | Image of a teacher - ✓ "a teacher explaining a lesson"; ✗ "a dog running in a park" |

These embeddings are typically extracted from one of the model's intermediate layers, depending on the task. In transformers, it's often the output of the final attention layer.

## What a Word Embedding Actually Is

Word embeddings are nothing more or less than a form of word representation that helps bridge the gap between human understanding of language and machine understanding of that same language.

**One vector per term**

Unlike the bag-of-words model that produces a single number (e.g., a count of the occurrence or importance of the term in a given document), word embeddings models produce one vector per term.

- In this model, the input is a corpus of documents and the output is a set of vectors known as "feature vectors" that represent the words in that corpus.
- Words are represented as vectors of fixed length (adjustable) - or embeddings - where words with close meaning tend to have similar embeddings.
- Each token (word of the vocabulary) is converted into numbers and has its own vector.

## The Simplest Case: One-Hot Encoding

The simplest example of word embedding is one-hot encoding. In this coding, the size is given by the number of words in the vocabulary. Each word embedding is predominantly zero-padded. The exception occurs in the word itself, with the value 1. Basically it is a Boolean bag-of-words model.

**Example - one-hot encoding for a 3-word vocabulary**

| **Word** | **Index 0** | **Index 1** | **Index 2** |
| -------- | ----------- | ----------- | ----------- |
| apple    | 1           | 0           | 0           |
| banana   | 0           | 1           | 0           |
| king     | 0           | 0           | 1           |

## Problems with One-Hot Encoding

The one-hot encoding representation suffers from the same problems previously mentioned in the context of the bag-of-words model:

<div class="joplin-table-wrapper"><table><tbody><tr><th><ul><li>The number of dimensions (columns in this case) grows linearly as new words are added to the vocabulary.</li><li>The generated matrix is extremely sparse. For a vocabulary of 50k words, each word is represented by 49,999 zeros and a single "one", generating problems in terms of memory.</li><li>Plus, there is no place for sharing semantic information between words. All words are at the same distance in three-dimensional space.</li></ul></th></tr></tbody></table></div>

## The Solution: Dense, Lower-Dimensional Vectors

The solution is to reduce the size of the embeddings. We can, for example, represent the 3 vocabulary words using 2-dimensional vectors that say something more useful about the word - that is, that describe it better.

**What this buys us**

In this new representation, similar words have similar embeddings/vectors. For example, "apple" is now closer to "banana" than to "king". The matrix is also less sparse (and takes up less space in memory), and we can add new words to the vocabulary without increasing its dimensionality.

**Example - the same 3 words as 2-D embeddings**

| **Word** | **Dim 1** | **Dim 2** |
| -------- | --------- | --------- |
| apple    | 0.25      | 0.16      |
| banana   | 0.33      | 0.10      |
| king     | 0.29      | 0.68      |
| queen    | 0.51      | 0.71      |

## Embeddings Live in a High-Dimensional Space

These vectors exist in a high-dimensional space (often with hundreds or thousands of dimensions). Each word in the vocabulary has its own vector and its own position in this space. Unrelated products are further apart.

**Example - 300-dimensional vectors**

Sock → \[1,3,4,1,2,6,…,3,7,8\] (300-dimensional vector)

Shoe → \[0,1,0,0,0,0,…,0,0,0\] (300-dimensional vector)

**Look-up table**

For each vocabulary token, a look-up table contains its embedding: the token's index in the vocabulary maps to a row of the embedding table (embedding dimension across, vocabulary size down).

## Key Properties of Embeddings

The beauty of embeddings lies in their ability to capture the underlying semantics and relationships between different categories. Some of its properties are:

**Dense Representation**

While methods like one-hot encoding lead to sparse vectors (mostly zeros with a single one), embeddings result in dense vectors where every dimension can contain any real number. Dense vectors are more memory-efficient and can capture more information in fewer dimensions compared to sparse representations.

**Semantic Meaning**

One of the primary goals of embeddings is to represent data in such a way that the spatial distances between vectors correlate with semantic similarities. In a well-trained word embedding space, synonyms or related words will be closer to each other. For instance, "king" and "queen" would have vectors that are near each other.

**Dimensionality Reduction**

Embeddings help in reducing the dimensionality of data. Instead of having a dimension for every possible category, the data is represented in a much smaller, fixed-size space. This leads to more efficient storage and computation, especially when dealing with a large number of categories.

# One-Minute Recap

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Bag-of-Words vs Word Embeddings</strong></p><ul><li><strong>Bag-of-Words: </strong>puts words in a "bag", counts occurrences, ignores order. Weighting can be Binary, TF, or TF.IDF. Simple, but produces large sparse matrices, ignores meaning/order, and can't handle synonyms.</li><li><strong>One-hot encoding: </strong>the simplest embedding - a Boolean bag-of-words; still sparse, grows with vocabulary, and shares no semantic information.</li><li><strong>Word Embeddings: </strong>one dense vector per term, learned from context (distributional hypothesis). Similar words get similar vectors - dense, semantic, and dimensionality-reduced.</li></ul></th></tr></tbody></table></div>

# Acknowledgements & References (from the slides)

This presentation was developed by Ricardo Campos, Assistant Professor at the University of Beira Interior (UBI) and researcher of LIAAD - INESC TEC. Licensed under CC BY-NC.

Citation: Campos, Ricardo. (2026). Text Representation.

Reference bibliography and sources cited on the slides:

- Jaime Arguello (University of North Carolina)
- Trevor Cohn (University of Melbourne)
- machinelearningmastery.com/gentle-introduction-bag-words-model/
- towardsdatascience.com/introduction-to-text-representations-for-language-processing-part-1-dc6e8068b8a4
- sabankara.medium.com/vector-space-models-7934a47a5f5
- towardsdatascience.com/text-embeddings-comprehensive-guide-afd97fce8fb5
- python-course.eu/machine-learning/natural-language-processing-with-python.php
- ldabook.com/word-representations.html
- aiml.com/what-are-the-advantages-and-disadvantages-of-bag-of-words-model/
- opencv.org/vector-embeddings/
- towardsdatascience.com/deep-learning-for-nlp-word-embeddings-4f5c90bcdab5
- norahsakal.com/tutorials/ai_for_ecommerce/aws_titan_image_embeddings/what_are_embeddings/
- lena-voita.github.io/nlp_course/word_embeddings.html
- pinecone.io/learn/series/nlp/dense-vector-embeddings-nlp/
- medium.com/@hari4om/word-embedding-d816f643140
- medium.com/@shaikhrayyan123/qdrant-using-fastembed-for-rapid-embedding-generation-a-benchmark-and-guide-dc105252c399