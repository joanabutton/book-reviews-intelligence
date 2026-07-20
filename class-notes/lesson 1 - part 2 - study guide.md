#### **STUDY GUIDE** 

# **Introduction to NLP** 

_Natural Language Processing — Executive Master in Data Science, Business Analytics and AI_ 

**Lecturer: Ricardo Campos** 

Porto Business School / University of Porto — Porto, Portugal, 2026 

🎄 **_A tidy, colourful recap to take you into the holidays_** 🎄 

## **Learning Objectives** 

By the end of this unit, you should be able to: 

- Understand the fundamental concepts of Natural Language Processing, recognizing the relationship between human language and computational language processing. 

- Identify the main historical milestones and the evolution of NLP over time. 

- Understand the different stages of an NLP pipeline (workflow). 

- Recognize relevant applications and use cases of NLP. 

- Become familiar with some of the main libraries used in the development of NLP systems. 

- Identify examples of scientific competitions and evaluation initiatives (shared tasks) in the field. 

- Acquire an introductory perspective on the challenges and resources associated with NLP for Portuguese. 

### **Class Agenda** 

- 1. NLP Definition 

- 2. From Language to NLP 

- 3. History and Evolution of NLP 

- 4. NLP Workflow 

- 5. Applications and Use Cases 

- 6. Shared Tasks 

- 7. Core NLP Libraries 

- 8. NLP for Portuguese 

## **1 · NLP Definition — What is NLP?** 

#### **_Natural language, as a starting point_** 

Natural language refers to any language that has developed organically among humans through use and social interaction, as opposed to being artificially constructed. It is used for everyday communication and is characterized by a set of rules (grammar), a vocabulary, and often ambiguity and variability in meaning. 

#### **_Definition of NLP_** 

Natural Language Processing (NLP) is a subfield of Artificial Intelligence (AI) focused on enabling machines to understand, interpret, and generate human language. 

It builds on computational linguistics, an interdisciplinary field concerned with the computational processing and modelling of natural language, and with the study of computational approaches to linguistic questions. 

_<mark>...the scientific study of language from a computational perspective. Computational linguists are interested in providing</mark> computational models of various kinds of linguistic phenomena._ 

**<mark>— The Association for Computational Linguistics (ACL) — definition of computational linguistics</mark>** 

#### **_Deriving meaning from text — and why it's tricky_** 

A primary goal of NLP is to derive meaning from text. Understanding a text, whether by a human being or by a computer, implies that units of meaning be identified in the text, and that the rules composing these units — together with the corresponding meaning units — provide the complete meaning of the text. 

The lecture illustrates this with a playful example: imagine analysing the tweet "Pants were missing." You identify the subject ("my pants") and the verb ("missing") — but what do you really get from this? The literal reading and the intended reading can diverge, showing how meaning is not just the sum of words. 

#### **_Sentiment can flip depending on context_** 

_This vacuum cleaner really sucks._ 

**<mark>— Worked example on sentiment and context</mark>** 

The subject here is the vacuum cleaner, but what should the sentiment be? The term "sucks" generally represents a negative sentiment, but the meaning could change when it is paired with a vacuum cleaner: a vacuum cleaner cleans by creating suction, so saying it "really sucks" could actually describe it working well. 

#### **_Not every question is what it seems_** 

_Hey bro, where to eat nice food ah?_ 

**<mark>— Worked example on literal vs. intended meaning</mark>** 

Does this sentence mean the food is nice? No — this is actually just a question. 

## **2 · From Language to NLP** 

Linguistics is the scientific study of language, focusing on how language is structured (form) and how it conveys meaning. It examines multiple levels of language, from sounds and words to sentences and discourse. This domain helps address challenges in NLP like ambiguity, context sensitivity, slang, and irony, making human-computer language interaction more natural and effective. 

#### **_Level 1 — Phonetics and Phonology_** 

The first level of linguistic structure involves phonetics and phonology, which deal with the sounds of language. 

- Phonology studies the rules that organize patterns of sounds in human languages. It deals with how sounds function within a particular language or languages. 

- Phonetics studies how speech sounds are produced (articulatory), transmitted (acoustic), and perceived (auditory). It does not concern a specific language. 

Example — Speech Recognition: recognizing the difference between "I scream" and "ice cream" requires phonetic disambiguation. 

#### **_Level 2 — Morphology_** 

Morphology is the branch of linguistics concerned with the internal structure of words, how they are formed, and how they relate to other words in the same language. It sits between phonology (sound) and syntax (sentence structure). 

It forms new words by adding prefixes or suffixes, often changing meaning or part of speech. Examples: happy → unhappy (prefix); teach → teacher (suffix). 

Example — Tokenization in morphologically rich languages: languages like Turkish, Finnish, or Arabic encode a lot of information in single words. The challenge is how to split and analyze such words into meaningful parts. 

#### **_Level 3 — Lexical_** 

Lexical, essentially, refers to dictionary access and obtaining the properties of the word. 

- Part of Speech: identifying if a word is a noun, verb, adjective, etc. E.g., "run" can be tagged as a verb ("they run every morning") or as a noun ("he went for a run"). 

- Lemma: mapping word forms to their canonical (dictionary) form. E.g., "running", "ran" → lemma: "run". 

Example — Word Sense Disambiguation (WSD): determining the correct meaning of a polysemous word (a single word with multiple related meanings) in context. E.g., "Bank" (financial institution, side of a river) — "He went to the bank to fish." 

We as humans have developed an understanding of a lot of nuances of natural language. That is why when we say "I LOVE you, honey" vs. "Let's make LOVE, honey" we mean different things. Since we understand the basic difference between the two phrases, our responses are very different. It is these very intricacies in natural language understanding that we want to teach to a machine. 

What this could mean is that when your future robot dog hears "I love you, Jimmy", he would know LOVE is a Verb, and that it's an emotion being expressed — to which he would respond in a certain way. And maybe when you are telling your partner "Let's make LOVE", the dog would just stay out of your business. 

The primary use case being highlighted here is how important it is to understand the difference in the usage of the word LOVE in different contexts. To understand the meaning of any sentence, we need to understand its proper structure and the relationship between the words in it. 

In NLP, the most basic models are based on the Bag of Words (BoW) approach or technique, but such models fail to capture the structure of sentences and the syntactic relations between words. To overcome this issue, we need to learn POS Tagging. 

#### **_Part-of-Speech (POS) Tagging_** 

Part-of-speech (POS) tagging is a popular Natural Language Processing process which refers to categorizing words in a text (corpus) in correspondence with a particular part of speech, depending on the definition of the word and its context. 

Input: a sequence of word tokens w ("Well, she and young John walk to school slowly"). Output: a sequence of part-of-speech tags t, one per word. 

Identifying part-of-speech tags is much more complicated than simply mapping words to their part-of-speech tags. This is because POS tagging is not generic: it is quite possible for a single word to have a different part-of-speech tag in different sentences based on different contexts, so a generic mapping for POS tags is impossible. 

As you can see, it is not possible to manually find out different part-of-speech tags for a given corpus. New types of contexts and new words keep appearing in dictionaries in various languages, and manual POS tagging is not scalable in itself — that is why we rely on machine-based POS tagging. 

#### **_The nine parts of speech_** 

Back in school we learned that the part of speech indicates the function of any word — what it means in any sentence. There are commonly nine parts of speech, and a word needs to fit into the proper part of speech to make sense in the sentence: 

- Noun (N): the name of a person, place, thing, or idea. Examples: John, London, Table, Teacher, Pen, City, Happiness, Hope. 

- Verb (V): words used to describe certain actions. Examples: Read, Eat, Go, Speak, Run, Play, Live, Have, Like, Are. 

- Pronoun (PRO): a word used in place of a noun. Examples: I, We, They, You, He, She, It, Me, Us, Them, Him, Her, This, That. 

- Adjective (ADJ): modifies or describes a noun or pronoun. "Beautiful flower" has the noun (N) flower described by the adjective (ADJ) beautiful. Other examples: Big, Happy, Green, Young, Fun, Crazy, Three. 

- Adverb (ADV): usually acts as a modifier for other words including nouns, adjectives, verbs, or other adverbs. "Very beautiful flower" has the adverb (ADV) very, modifying the adjective (ADJ) beautiful. Other examples: Slowly, Quietly, Always, Never, Too. 

- Preposition (P): a word placed before a noun or pronoun to form a phrase modifying another word in the sentence. Examples: At, On, In, From, With, Near, Between, About, Under. 

- Conjunction (CON): joins words, phrases, or clauses. Examples: And, Or, But, Because, So, Yet, Unless, Since, If. 

- Interjection (INT): a word used to express emotion. Examples: Ouch! Wow! Great! Help! Oh! Hey! Hi! 

- Determiner or Article (DET): a grammatical marker of definiteness (the) or indefiniteness (a, an). These are not always considered POS but are often included in POS tagging libraries. 

The process of classifying words into their parts of speech and labeling them accordingly is known as part-of-speech tagging. The collection of tags used for a particular task is known as a tagset. The Universal tagset of NLTK comprises 12 tag classes: 

Verb, Noun, Pronouns, Adjectives, Adverbs, Adpositions, Conjunctions, Determiners, Cardinal Numbers, Particles, Other/Foreign words, and Punctuations. This dataset has 3,914 tagged sentences and a vocabulary of 12,408 words. 

#### **_Why POS tagging matters (applications)_** 

Part-of-Speech tagging in itself may not be the solution to any particular NLP problem — it is mostly used as a pre-processing step to make it easier to solve more applicative problems. A few applications: 

- Cleaning/filtering text (e.g., removing punctuation, extracting only nouns). 

- Understanding the meaning of a sentence. 

- Extracting relationships and building a knowledge graph. 

- Word sense disambiguation. Example: (1) "Please book my flight for New York"; (2) "I like to read a book on New York." In both sentences the keyword book is used, but in sentence one it is a verb, while in sentence two it is a noun. 

- Word sense disambiguation, further example: look at how a student, Peter, interpreted the word expand — a word's meaning can shift depending on the sentence it appears in. 

- Machine Translation. In Danish, "fisk" can be a verb or a noun. In "Fisk en fisk", a POS tagger is needed to know the first is a verb and the second is a noun, so downstream tasks (like machine translation) can use two different words in French — pêche (verb) or poisson (noun). 

- Text to Speech. The same word can be pronounced differently depending on its meaning. E.g., "They refuse to permit us to obtain the refuse permit." "Refuse" appears twice with two meanings: refUSE (verb, "deny") and REFuse (noun, "trash") — these are not homophones, so we need to know which word is used to pronounce the text correctly. For this reason, text-to-speech systems usually perform POS-tagging. 

#### **_Four groups of POS-tagging algorithms_** 

- Lexical Based Methods: assigns the POS tag based on the frequency with which a word occurs with a particular tag — the tag encountered most frequently with the word in the training set is assigned to an ambiguous instance of that word. For instance, if "bear" was mostly annotated as a noun in the training set, it would be considered as such. There is no probability for words that do not exist in the corpus. 

- Rule-Based Methods: one of the oldest tagging techniques. Rule-based taggers use a dictionary or lexicon to get possible tags for each word; if a word has more than one possible tag, hand-written rules identify the correct tag. Example rule: words ending with "ed" or "ing" must be assigned to a verb. Rule-based techniques can be combined with lexical-based approaches to tag words not present in the training corpus but present in the testing data. 

- Probabilistic Methods: assigns POS tags based on the probability of a particular tag sequence occurring. Conditional Random Fields (CRFs) and Hidden Markov Models (HMMs) are probabilistic approaches used to assign a POS tag. 

- Deep Learning Methods: Recurrent Neural Networks can also be used for POS tagging. 

Worked example (Markov-style reasoning): taking the text "Why not tell someone?", imagine the sentence is truncated to "Why not tell …" and we want to determine whether the following word is a noun, verb, adverb, or some other part of speech. If you're familiar with English, you'd instantly identify the verb and assume the next word is more likely a noun than another verb — the POS tag assigned to the next word is dependent on the POS tag of the previous word. 

By associating numbers with each arrow direction (implying the likelihood of the next word given the current word), we can say there is a higher likelihood the next word would be a noun rather than a verb if we are currently on a verb — a smallscale example of how a Markov Model works. 

There are many tools containing POS taggers, including NLTK, TextBlob, spaCy, Stanford CoreNLP, and Apache OpenNLP. Applying the nltk and the spacy library to the same text, the first occurrence of "lives" was marked as a verb, while the latter was annotated as a noun — showing that context-dependent tagging is not always identical across libraries. 

#### **_Level 4 — Syntactic_** 

Syntax governs sentence structure and word order, defining how different parts of speech relate to one another in meaningful ways. It involves a series of steps, including tokenization, part-of-speech tagging, and parsing (aka chunking — the process of analyzing the grammatical structure of a sentence, including identifying the subject, verb, and object). 

Phrase Structure example: [S [NP The cat] [VP sat [PP on [NP the mat]]]] 

Dependencies: sat → subject: cat; sat → object: mat. This sentence follows the canonical SVO (Subject–Verb–Object) order in English. 

Syntactic processing is a crucial component of many NLP tasks, including machine translation, sentiment analysis, questionanswering, and text generation. By understanding the grammatical structure of a sentence, computers can generate more natural and fluent textual content. 

Worked example: analysing the review "I was feeling a lit bit hesitant about this phone but trust me this phone is made in India and I'm totally against these phone manufacturers" on parts-of-speech.info reveals patterns: an Adjective-Noun combination ("awesome phone") and grey combinations (nouns in sequence, like "phone manufacturers") stand out — bringing us to chunking. 

#### **_Chunking (shallow parsing)_** 

Chunking is a process of extracting phrases from unstructured text. It can break down sentences into phrases that are more useful than single words (which cannot encapsulate the complete meaning of a text) and provide meaningful outcomes — e.g., "South Africa" as a single unit instead of "South" and "Africa" as separate words. 

For instance, the noun phrase "the little yellow dog" is more informative than simply having "dog". The same way, "the cat" is more informative than just having "cat". 

Chunking is a step following POS tagging that structures the sentence into "chunks". It uses POS tags as input and provides chunks as output. Similar to POS tags, there is a standard set of chunk tags such as Noun Phrase (NP) and Verb Phrase (VP). Applied to an example input, we can observe two noun-phrase (NP) chunks: "the little yellow dog" and "the cat". 

Worked example: analysing a customer care call transcript to identify common complaints so frequent workflows can be automated follows a pattern like <Verb> <other POS> <Noun>. 

Worked example: extracting a doctor's suggestions from consultation notes. The extracted chunks read: "Use Coccyx cushion"; "Apply ice"; "Continue physiotherapy"; "strengthening exercises". 

To learn how to implement chunking, some knowledge of Regular Expressions (regex) is required. Regex defines what types of substring need to be selected from a text, following specific format rules. 

There are no pre-defined chunking rules, but you can combine them according to need. For example, to tag Noun, verb (past tense), adjective, and coordinating conjunction from a sentence, you could use the rule: chunk:{<NN.?>*<VBD.?>*<JJ.?>*<CC>?} 

#### **_Dependency Parsing_** 

Sentence parsing can be helpful in understanding the meaning, structure, and syntactical relationships in sentences. Two common types are dependency and constituency parsing. 

Dependency Parsing is the process of analyzing the grammatical structure in a sentence and finding out related words, as well as the type of relationship between them. Each parent-child relationship has one head (e.g., car) and a dependent (e.g., black) that modifies the head, and is labeled according to the nature of the dependency between them. 

The basic principle behind a dependency grammar is that in any sentence in the language, all words except one have some relationship or dependency on other words in the sentence. The word that has no dependency is called the root of the sentence — the verb is taken as the root in most cases. All other words are directly or indirectly linked to the root using links (the dependencies). 

Worked example: in "barked", the root node explicitly marks the head of the entire sentence structure; barked → is head of → dog. 

Dependency grammar has multiple use cases, for instance: Named Entity Recognition, Question-Answering systems, and Coreference resolution (mapping pronouns to the respective noun phrases). Several tools can be used for dependency parsing, including spaCy. 

#### **_Constituency Parsing_** 

Constituency Parsing is the process of analyzing sentences by breaking them down into sub-phrases, also known as constituents. These sub-phrases belong to a specific category of grammar like NP (noun phrase) and VP (verb phrase). 

Worked example: for the sentence "The little yellow dog barked at the cat.", the constituency parse tree divides the sentence into sub-phrases (NP – Noun Phrase; VP – Verb Phrase; PP – Prepositional Phrase) until only the words remain at the terminals, with POS tags (DT, JJ, NN, VBD, IN) directly attached to each word. 

A dependency parse links words together based on their connections, while a constituency parse tree denotes the subdivision of a text into sub-phrases. You should choose the parser type most closely related to your objective: if you're looking for subphrases inside a sentence, use constituency parsing; if you're interested in the connection between words, use dependency parsing. 

#### **_Level 5 — Semantic_** 

Semantics is the level of linguistic structure concerned with meaning — specifically, how words, phrases, and sentences represent real-world concepts and how they relate to one another. 

Worked example: "John (agent) drove Mary (patient) from Austin (source) to Dallas (destination) in his Toyota (instrument)." For each clause, we determine the semantic role played by each noun phrase that is an argument to the verb. 

- Semantic Role Labeling (SRL): identify who did what to whom, when, and where. 

- Named Entity Recognition (NER): recognize entities like people, organizations, dates, and places. 

In linguistics, a predicate refers to the main verb in the sentence. The predicate takes arguments, and the role of Semantic Role Labelling (SRL), or shallow semantic parsing, is to determine how these arguments are semantically related to the predicate. Contrary to syntactic analysis (such as chunking or dependency parsing), this task acts on a semantic level and is responsible for capturing predicate-argument relations, such as "who did what to whom", towards making sense of a sentence's interpretation. 

Worked example: SRL applied to "Kristina hit Scott with a baseball yesterday." 

A Portuguese-language example shows the semantic roles for a sentence with subject ("Vera"), a verb making up the predicate ("apagou"), and an object ("a luz"): the predicate is tagged as the Relation, the subject as Arg0, and the object as Arg1. 

Either constituent or dependency parsing will analyze sentences syntactically, but syntactic relations don't necessarily help determine semantic roles. One way to understand SRL is via an analogy to image captioning: we extract main objects in a picture, how they are related, and the background scene — this is precisely what SRL does, but from unstructured input text. Such understanding goes beyond syntax. 

SRL is useful in any NLP application requiring semantic understanding: machine translation, information extraction, text summarization, question answering, and more. For example, predicates and heads of roles help in document summarization. 

#### **_Level 6 — Discourse_** 

Discourse refers to the structure and interpretation of sequences of sentences beyond the individual sentence level. It involves how sentences are connected to form coherent texts. 

Worked example — Coreference: in "I voted for Nader because he was most aligned with my values," she said, "She" refers back to "my" and "I". Coreference is still far from perfect in many languages and domains. 

Coreference Resolution tries to find all linguistic expressions in a given text that refer to the same real-world entity — that is, it is the task of determining whether two or more mentions corefer (whether they refer to the same entity). 

Reference, in NLP, is a linguistic process where one word in a sentence or discourse may refer to another word or entity. The task of resolving such references is known as Reference Resolution. Coreference Resolution in particular is the process of resolving pronouns to identify which entities they refer to — it is also a kind of Reference Resolution. The entities resolved may be a person, place, organization, or event. 

References are usually of two kinds: Exophor and Endophor. 

- Endophor refers to an entity that appears in the discourse. There are primarily two kinds of Endophors: 

   - Anaphor: a situation wherein the referential entity or referent appears before its referencing pronoun in the discourse. 

   - Cataphor: a situation wherein the entity or referent occurs later than its referencing pronoun in the discourse. 

- Exophor refers to an entity that does not appear in the discourse. 

Coreference resolution is used in a variety of NLP tasks, such as: text understanding, document summarization, information extraction, sentiment analysis, and machine translation. 

Worked example — Q&A engine: given the content "Joseph Robinette Biden Jr. is an American politician who is the 46th and current president of the United States. A member of the Democratic Party, he served as the 47th vice president from 2009 to 2017 under Barack Obama and represented Delaware in the United States Senate from 1973 to 2009," if we ask "Who served as the 47th vice president from 2009 to 2017?", a Q&A engine without reference resolution would answer "he served as the 47th vice president..." — not the name we want. Coreference resolution lets the system know "he" refers to Joseph Robinette Biden, so it can replace "he" (and any other mentions) behind the scenes and give an appropriate answer. 

Worked example — clustering entities: for "I gave my laptop to Andrew because he told me that he needs it to do his assignment," Peter said, the first task in Coreference Resolution is to group words into several groups by considering entities. The main entities here are Andrew, Peter, and Peter's Laptop. Combining items this way is referred to as clustering or 

grouping — taking arbitrary objects and grouping them into clusters within which items share a common theme (this can range from words in NLP, through movie categories on Netflix, to grouping food by nutritional value). 

There are many ways one may group, but what's important is that things in the same group possess similar properties and are as different as possible from other clusters. Here the "property" we are looking for is spans referring to the same realworld entity. There is no single definition of a real-world entity, but we can define it simply as an arbitrary object that doesn't need any extra context to clarify what it is — in the example, "Peter" or "Andrew". On the other hand, "his" or "he" are not real-world entities, since they must be accompanied by additional background information. 

The resulting groups from the example are: [Andrew, he, his]; [Peter, I, me]; [my laptop, it]. Next, the pronouns are replaced by real-world entities, resulting in a text without any pronouns while still being valid grammatically and semantically. 

#### **_Level 7 — Pragmatics_** 

Pragmatics studies how language is used in context to convey meaning beyond the literal interpretation of words and sentences. It involves understanding speaker intentions, implied meanings, social norms, and how context influences interpretation. 

Speech acts: saying "Can you pass the salt?" in a dinner setting is not just a question about ability, but a polite request to pass the salt. 

Implicature: if someone says, "It's cold in here," they might be indirectly suggesting to close a window. 

Pragmatic meaning often requires real-world knowledge and reasoning beyond text. Sarcasm, irony, and humor are particularly difficult for models to detect and interpret correctly. 

#### **_When Language Gets Messy — Key Challenges_** 

Despite significant advances in Natural Language Processing, many challenges remain due to the complexity, variability, and subtlety of human language: 

- Ambiguity. Language can be ambiguous at multiple levels (lexical, syntactic, semantic). For example, the sentence "I saw the man with the telescope" can have more than one interpretation. Disambiguating meaning requires sophisticated contextual understanding. 

- Contextual Words. Words like "bank" change meaning based on context. A robust NLP system must consider surrounding words, discourse, and real-world knowledge to interpret them correctly. 

- Colloquialisms and Slang. Informal expressions like "gonna" may be hard to parse or interpret correctly. Models trained on formal text may fail to understand these. 

- Synonyms. Multiple words (e.g., happy, glad, pleased) may convey the same meaning. NLP systems must normalize or map these appropriately, especially for search or semantic understanding. 

- Irony, Sarcasm, and Tonal Differences. Detecting sarcasm (e.g., "Great job!" after a mistake) is extremely difficult since it often contradicts the literal meaning. These expressions require tone, context, and sometimes external knowledge. 

- Metaphors ("time is a thief"), puns, and poetic language challenge literal interpretation. Understanding figurative language is an ongoing research problem in NLP. 

- Data Sparsity for Low-Resource Languages. Many languages lack large, annotated datasets. Developing NLP tools for these languages is a significant challenge and a growing area of interest. 

- Multimodal Understanding. Human communication often involves not just text, but also images, audio, or gestures. Integrating NLP with other modalities is complex but increasingly necessary for realistic applications. 

**3 · History and Evolution of NLP** 

NLP has evolved through symbolic, statistical, and neural paradigms. 

#### **_The Turing Test as a starting point_** 

Computers were developed and the Turing Test was performed to determine the intelligence of computers. 

#### **_Symbolic NLP (early 1950s – 1970s)_** 

The norm from the early 1950s through the 1970s: symbolic NLP represented early NLP systems relying on hand-crafted linguistic rules (rule-based). The computer was given a defined set of rules developed by linguists to determine how it should process language. 

#### **_Statistical NLP (launched in the 1990s)_** 

Launched in the 1990s, statistical NLP introduced NLP algorithms from machine learning. With ML, data-driven NLP-based systems were able to use unstructured data beyond their predefined dictionaries, enabling significant advancement in NLP capabilities and applications. 

#### **_Neural NLP (2000s onward)_** 

In the 2000s, deep neural network-style ML principles began to be applied to NLP. Powered by ML, neural networks are designed to mimic the way the human brain stores and uses information. 

#### **_NLP Timeline_** 

The lecture presents a visual NLP timeline tracing this evolution — from early rule-based (symbolic) systems, through the statistical turn of the 1990s, to the neural and deep-learning-driven NLP of the 2000s onward, leading up to today's Large Language Models. 

**4 · NLP Workflow** 

The lecture presents an end-to-end NLP pipeline, moving from raw data all the way to evaluation: 

#### **_Step 1 — Data Acquisition_** 

The pipeline begins with data: this can be Unstructured or Structured Data. 

#### **_Step 2 — Text Processing_** 

Raw text is processed through several sub-steps: Text cleaning, sentence splitting, tokenization, and normalization. 

#### **_Step 3 — Text Representation_** 

Processed text is converted into numerical representations that models can use, through Feature Engineering, using approaches such as: Bag-of-Words, TF-IDF, and Word Embeddings. 

#### **_Step 4 — Neural NLP_** 

This is where deep-learning-based approaches come in: Deep Learning, Transformers, LLMs, and GPT. 

#### **_Step 5 — NLP Tasks_** 

The processed and represented text feeds into concrete downstream tasks: Classification, Q&A, Translation, and Summarization. 

#### **_Step 6 — Evaluation_** 

Finally, model outputs are evaluated using Metrics such as F1-Score, Precision, and Recall. 

_____________________________________________________________________________________________________________________________ 

## **5 · Applications and Use Cases** 

#### **_NLP Applications — the big picture_** 

The lecture builds up a list of core NLP application areas: 

- Machine Translation (Google Translate, DeepL) 

- Sentiment Analysis 

- Q&A 

- Information Retrieval 

- Text Generation 

- Text Classification 

- Text Simplification 

- Text Summarization 

- Speech Recognition 

#### **_Use Cases — Finance_** 

Credit Scoring — Task: estimate the risk of lending to a customer. How NLP helps: analyze textual data from loan applications, customer support transcripts, or social media posts (in regions where this is legally and ethically allowed) to detect behavioral or linguistic signals of financial distress. Example: NLP models identify phrases like "lost my job" or "struggling with payments" in open-ended loan applications that may signal high credit risk. 

Document Search & Retrieval — Task: find specific information in large volumes of financial documents (e.g., investor reports, contracts). How NLP helps: use semantic search or question-answering models to retrieve relevant paragraphs across thousands of pages. Example: a compliance officer types "Has the company disclosed cybersecurity risks in 2023?" and receives the exact clause in the 10-K filing. 

Stock Market Prediction — Task: forecast stock prices or volatility based on market sentiment. How NLP helps: sentiment analysis and event extraction from news articles, earnings call transcripts, or financial social media (like Twitter or Reddit). Example: a sudden increase in negative sentiment toward a tech company on financial news platforms triggers a short-term drop in its stock price, which can be anticipated using NLP-based trend analysis. 

Financial Summarization — Task: create short summaries of earnings reports, filings, or analyst notes. How NLP helps: use abstractive summarization to produce clear, human-readable overviews. Example: from a 20-page earnings call transcript, generate a paragraph summarizing key revenue changes, growth projections, and leadership commentary. 

#### **_Use Cases — Governance_** 

Meeting Minutes Summarization — Task: make municipal meeting minutes more accessible to the general public. How NLP helps: use summarization and simplification to produce short, plain-language summaries of council meetings. Example: instead of reading a 30-page transcript, citizens can read a 5-line summary: "City Council approved expansion of the cycling path network, allocated €200,000 for road repairs, and discussed noise complaints in Bairro Azul." 

Aggregation of Voting Outcomes from Meeting Minutes — Task: identify and summarize the results of deliberative votes held during municipal council meetings. How NLP helps: use named entity recognition, sentence classification, and relation extraction to detect voting events in unstructured meeting minutes (who voted, on what issue, and what the outcome was). Example: the system identifies a segment like "The proposal for the new school budget was approved with 7 votes in favor, 3 against, and 1 abstention," extracts the motion, tallies the votes, and records the result in a structured database. 

Text Simplification of Meeting Minutes — Task: municipal meeting minutes are often written in formal, bureaucratic language that's difficult for the general public to understand. How NLP helps: text simplification models can rewrite complex segments into plain, accessible language without losing meaning. Example — Original: "The executive branch, in compliance with regulatory framework 22-A/2021, submitted for deliberation the revised mobility plan." Simplified: "The city council presented an updated mobility plan for discussion, following the current law." This enhances transparency and enables broader civic engagement. 

Information Retrieval — Task: citizens, journalists, or officials may want to retrieve discussions or decisions on specific topics (e.g., "bike lane expansion" or "school renovations") across years of archived minutes. How NLP helps: instead of keywordbased search, semantic search models (e.g., sentence embeddings with vector search) can understand queries and retrieve relevant discussions even if terminology differs. Example: a search for "transportation safety for children" could surface minutes discussing "speed limit changes near schools", even if those exact words weren't used in the query. This improves discoverability and supports policy tracking over time. 

#### **_Use Cases — Healthcare_** 

Clinical Entity Visualization and Explanation Generation — Task: enhance understanding of retrieved clinical case reports by visualizing key clinical entities and generating textual explanations. How NLP helps: apply named entity recognition (NER) to identify and highlight clinical entities within the text, and use a large language model (LLM) to generate concise explanations, facilitating easier comparison of case reports. Example: NER identifies entities like "medication," "dosage," and "treatment duration" in a treatment regimen, and the LLM generates an explanation such as "The patient was prescribed Medication X at a dosage of Y mg daily for Z weeks," aiding the physician in quickly grasping treatment details. 

Summarize radiology reports — Task: structure and summarize radiology reports for integration into electronic health records (EHR). How NLP helps: apply sequence labeling and summarization techniques to identify key clinical findings and impressions from lengthy radiologist dictations. Example: from a report saying "Chest CT shows bilateral ground-glass opacities with no pleural effusion," NLP extracts a structured output: finding: ground-glass opacities, location: bilateral lungs, pleural effusion: absent. 

Adverse drug reactions — Task: identify adverse drug reactions from unstructured clinical notes. How NLP helps: use entity recognition and relation extraction to link medications to potential side effects mentioned in text. Example: from a doctor's note like "Patient experienced nausea and dizziness after starting metformin," NLP models extract the relations metformin → nausea and metformin → dizziness, helping populate pharmacovigilance databases. 

#### **_Use Cases — Media_** 

Timeline Summarization — Task: timeline summarization of evolving news stories. How NLP helps: use event detection, temporal relation extraction, and clustering to generate structured timelines summarizing the progression of a complex news story (e.g., a war, a pandemic, a political scandal) over time. Example: for the COVID-19 pandemic, the system extracts key milestones from thousands of articles — such as "First case reported (Jan 2020)," "State of emergency declared (Mar 2020)," "Vaccine rollout begins (Dec 2020)" — generating a chronological narrative that helps readers understand how the situation evolved. 

Claim Detection — Task: fact-checking support via claim detection. How NLP helps: automatically identify check-worthy claims in political debates, interviews, or articles using sentence classification and semantic understanding models; these claims are then used to prompt evidence retrieval or human fact-checking. Example: in a televised interview transcript, the sentence "Unemployment dropped to the lowest rate in a decade" is flagged as a check-worthy claim and extracted for subsequent verification. 

Event Detection — Task: event detection in news streams. How NLP helps: leverage named entity recognition (NER), temporal tagging, and event extraction models to automatically detect and classify real-world events (e.g., protests, resignations, accidents) in real time across multiple news articles. Example: from a stream of news articles, the system detects a pattern of mentions indicating a labor strike in the transport sector starting in Lisbon on June 10, and classifies it as a "public protest" event. 

## **6 · Shared Tasks** 

Shared tasks are scientific competitions and evaluation initiatives that bring the NLP research community together around common benchmarks and datasets. 

#### **_TREC — Text REtrieval Conference_** 

**Source:** <u>TREC (NIST)</u> 

#### **_CLEF — Conference and Labs of the Evaluation Forum_** 

**Source:** <u>CLEF 2026</u> 

**Source:** <u>CLEF CheckThat! 2024 — Persuasion Detection Lab</u> 

**Source:** <u>The JOKER Project (2025)</u> 

#### **_SemEval_** 

**Source:** <u>SemEval 2025 — Task 10</u> 

_____________________________________________________________________________________________________________________________ 

## **7 · Core NLP Libraries** 

Several popular libraries are commonly used in Natural Language Processing (NLP) tasks. NLTK, spaCy, and Hugging Face Transformers are frequently cited as top choices — alongside a number of other widely-used tools. 

#### **_NLTK_** 

One of the earliest NLP libraries in Python, excellent for educational purposes. It includes tools for tokenization, stemming, parsing, and basic linguistic processing. 

#### **_spaCy_** 

A production-grade NLP library known for speed and ease of use. It includes pre-trained pipelines for named entity recognition, POS tagging, and dependency parsing. 

#### **_Hugging Face Transformers_** 

A game-changing library for accessing pre-trained transformer-based models like BERT, GPT, RoBERTa, and T5. It supports fine-tuning, inference, and model sharing across tasks. 

#### **_Stanza_** 

A collection of accurate and efficient tools for the linguistic analysis of many human languages. Starting from raw text to syntactic analysis and entity recognition, Stanza brings state-of-the-art NLP models to languages of your choosing. 

**Source:** <u>Stanza (Stanford NLP)</u> 

#### **_CoreNLP_** 

CoreNLP is your one-stop shop for natural language processing in Java! It enables users to derive linguistic annotations for text, including token and sentence boundaries, parts of speech, named entities, numeric and time values, dependency and constituency parses, coreference, sentiment, quote attributions, and relations. CoreNLP currently supports 8 languages: Arabic, Chinese, English, French, German, Hungarian, Italian, and Spanish. 

**Source:** <u>CoreNLP (Stanford NLP)</u> 

#### **_Apache OpenNLP_** 

The Apache OpenNLP library is a machine-learning-based toolkit (written in Java) for the processing of natural language text. It includes a sentence detector, a tokenizer, a part-of-speech (POS) tagger, named entity extraction, etc., and has a few APIs that can be easily integrated with a Java program. 

##### **Source:** <u>Apache OpenNLP</u> 

#### **_AllenNLP_** 

AllenNLP is a complete platform for solving natural language processing tasks in PyTorch. It offers a high-level configuration language to implement many common approaches in NLP, such as Dependency Parsing, Constituency Parsing, Semantic Role Labeling, Coreference Resolution, Open Information Extraction, NER, Q&A, etc. 

_______________________________________________________________________________________________________________ 

## **8 · NLP for Portuguese** 

#### **_Progress, Challenges, and Opportunities_** 

While NLP has made remarkable advances, most progress has centered on English. Portuguese, despite being one of the most spoken languages in the world, remains underrepresented in many language models and datasets. 

Developing robust NLP tools for Portuguese is essential for linguistic diversity, digital inclusion, and cultural representation. 

**Source:** <u>Expresso podcast —</u> "Há um risco de hiperconcentração dos grandes modelos de Inteligência Artificial na Microsoft e na Google", <u>avisa António Branco</u> 

#### **_BERTimbau_** 

A BERT model trained specifically for Portuguese, developed by NeuralMind (Brazil). It supports a wide range of NLP tasks like classification, NER, and question answering for PT-BR. 

#### **_Challenges that remain_** 

- Limited annotated datasets for European Portuguese. 

- Scarcity of domain-specific PT models (e.g., legal, medical, financial). 

- Few PT-based LLMs trained at scale from scratch. 

#### **_Portuguese NLP resources and initiatives_** 

- Evaristo.ai 

- PORTULAN CLARIN (NLP Resources Hub) — a major initiative supported by the Portuguese Foundation for Science and Technology (FCT), hosting corpora, tools, and lexical resources. 

- nlp.inesctec.pt — the NLP & Speech Processing group at INESC TEC. 

- text2story.inesctec.pt 

- storysense.inesctec.pt 

- pticola.inesctec.pt 

