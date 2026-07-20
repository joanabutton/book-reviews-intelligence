#### **STUDY GUIDE** 

# **Introduction to AI** 

_Natural Language Processing — Executive Master in Data Science, Business Analytics and AI_ 

**Lecturer: Ricardo Campos** 

Porto Business School / University of Porto — Porto, Portugal, 2026 

🎄 **_A tidy, colourful recap to take you into the holidays_** 🎄 

### **Acknowledgements and Authorship** 

This presentation was developed by Ricardo Campos, Assistant Professor at the University of Beira Interior (UBI) and researcher of LIAAD – INESC TEC. It is available under a CC BY-NC (Attribution-NonCommercial) license. 

Citation: Campos, Ricardo. (2026). Introduction to AI 

A .ppt version of the original presentation can be requested by emailing ricardo.campos@ubi.pt 

## **Learning Objectives** 

By the end of this unit, you should be able to: 

- Understand the concept of Artificial Intelligence and recognize examples of its application in everyday life. 

- Identify the main milestones in the evolution of AI, including the Turing Test. 

- Understand, at an introductory level, how intelligent systems learn from data. 

- Know the basic principles of Machine Learning, distinguishing between supervised, unsupervised, and reinforcement learning. 

- Understand, at an introductory level, the difference between discriminative and generative models, and the role of generative AI within Natural Language Processing. 

### **Class Agenda** 

- 1. What is AI 

- 2. A Brief History of AI 

- 3. How do Intelligent Systems Learn 

- 4. Machine Learning 

## **1 · What is AI?** 

#### **_Definition_** 

_Artificial intelligence is the science of making machines that can think like humans._ 

**<mark>— McCarthy (2007), What is Artificial Intelligence?</mark>** 

#### **_How did we get here?_** 

The lecture illustrates the evolutionary journey of intelligence with a classic image: early ape-like ancestors evolve step by step — through tool use (a spear), to modern humans — who ultimately create computers, and then AI-powered robots. The final image in the sequence shows a robot leading a human on a leash, prompting reflection on the changing relationship between humans and the intelligent systems we create. 

#### **_A useful closing perspective (end of the deck)_** 

_AI is, ultimately, a tool._ 

**<mark>— Closing remark of the lecture</mark>** 

## **2 · A Brief History of Artificial Intelligence** 

#### **_The Turing Test (1950)_** 

In 1950, British computer scientist Alan Turing published a paper, "Computing Machinery and Intelligence", while at the University of Manchester, setting out the Imitation Game. 

**Source:** <u>Turing, A.M. (1950). Computing machinery and intelligence. Mind, 59, 433–460.</u> 

Turing proposed a test with a human, an AI, and a human questioner (language-based interaction). The questioner's task is to identify which respondent is the AI and which is the human. 

_A machine is intelligent if its conversational responses are indistinguishable from a human's._ 

**<mark>— The Turing Test — core principle</mark>** 

This concept is called the Turing Test, which is based on the machine's ability to understand and generate natural language convincingly — precisely the objective of several NLP models. 

#### **_The AI Timeline (1943 – 2023)_** 

The lecture presents a visual timeline of AI's evolution. Key milestones are summarised below: 

|**Year**|**Milestone**|
|---|---|
|**1943**|McCulloch & Pitts publish a paper titled 'A Logical Calculus of Ideas Immanent in Nervous Activity', proposing the groundwork for neural<br>networks.|
|**1950**|Turing publishes 'Computing Machinery and Intelligence', proposing the Turing Test as a way to measure a machine's ability.|
|**1951**|Marvin Minsky and Dean Edmonds build SNARC, the first neural network computer.|
|**1956**|The Dartmouth Conference (organised by McCarthy, Minsky, Rochester, and Shannon) is held, marking the birth of AI as a field of study.|
|**1957**|Rosenblatt develops the Perceptron: the first artificial neural network capable of learning.|



|**Year**|**Milestone**|
|---|---|
|**1965**|Weizenbaum develops ELIZA: a natural language processing program that simulates conversation.|
|**1974**|The first AI winter begins, marked by a decline in funding and interest in AI research due to unrealistic expectations and limited progress.|
|**1980**|Expert systems gain popularity, with companies using them for financial forecasting and medical diagnoses.|
|**1986**|Hinton, Rumelhart, and Williams publish 'Learning Representations by Back-Propagating Errors', allowing much deeper neural networks to be<br>trained.|
|**1997**|IBM's Deep Blue defeats chess world champion Kasparov, marking the first time a computer beats a world champion in a complex game.|
|**2002**|iRobot introduces Roomba, the first mass-produced domestic robot vacuum cleaner with an AI-powered navigation system.|
|**2011**|IBM's Watson defeats two former Jeopardy! champions.|
|**2012**|AI startup DeepMind develops a deep neural network that can recognize cats in YouTube videos.|
|**2014**|Facebook creates DeepFace, a facial recognition system that can recognise faces with near-human accuracy.|
|**2015**|AlphaGo, developed by DeepMind, defeats world champion Lee Sedol in the game of Go.|
|**2017**|Google's AlphaZero defeats the world's best chess and shogi engines in a series of matches.|
|**2020**|OpenAI releases GPT-3, marking a significant breakthrough in natural language processing.|
|**2021**|DeepMind's AlphaFold2 solves the protein-folding problem, paving the way for new drug discoveries and medical breakthroughs.|
|**2022**|Google fires engineer Blake Lemoine over his claims that Google's Language Model for Dialogue Applications (LaMDA) was sentient.|
|**2023**|Artists file a class-action lawsuit against Stability AI, DeviantArt, and Midjourney for their use of Stable Diffusion to remix the copyrighted<br>works of millions of artists.|



#### **Has the Turing Test been passed?** 

In 2018, Google Duplex successfully made a hairdresser appointment over the phone in front of a crowd of 7,000. The receptionist was completely unaware that they were speaking to AI rather than a human. 

This event is considered by some to be a modern-day pass of the Turing Test, though it doesn't follow Alan Turing's original test format. 

More recently, GPT-4.5 was considered to pass a Turing test framework in a study involving 4 LLMs (ELIZA, GPT-4o, LLaMa3.1-405B, and GPT-4.5), where GPT-4.5 was judged to be the human 73% of the time by interrogators. 

#### **Does AI already have human-level intelligence?** 

The lecture references a Nature article discussing this very question, noting that by many reasonable criteria the vision of human-level machine intelligence laid out by Alan Turing in 1950 is now considered by some to be a reality, while a March 2025 survey by the Association for the Advancement of Artificial Intelligence found that 76% of leading researchers thought scaling up current AI approaches would be 'unlikely' or 'very unlikely' to yield AGI. 

#### **Why the Turing Test lost some of its prominence** 

Over time, the Turing Test has lost some of its prominence as a benchmark for machine intelligence. While it was groundbreaking in its time, many researchers now consider it too simplistic or limited to capture the full range of language capabilities in modern AI. 

The slide also displays newspaper-style headlines reflecting this debate: "Why the Turing Test Became Obsolete", "Is the Turing Test Dead? Researchers wonder whether improved large language models require new tests for machine intelligence", and "The Turing Test for AI Is Far Beyond Obsolete". 

#### **What replaced it: task-specific benchmarks** 

Task-specific benchmarks have also emerged, designed to evaluate not just whether a model can 'pass as human,' but how well it reasons, codes, summarizes and communicates — keeping the same spirit as the Turing Test: language as a proxy for intelligence. 

The lecture lists the 'Top 5 LLM Leaderboards': Massive Text Embedding Benchmark (evaluates text embedding models on multi-task and multilingual benchmarks), CanAiCode (ranks AI models for coding capabilities and code generation efficiency), The LMSYS Chatbot Arena (compares chatbot models in real-time conversational performance and user interactions), Open LLM (tracks and ranks open large language models across diverse tasks), and Hugging Face Open LLM (a comprehensive ranking of open-source language models hosted on Hugging Face). 

#### **Is AI already "pretty smart"?** 

If you're thinking that AI already seems pretty smart, that's understandable. We've seen AI do remarkable things in recent years, from generating coherent text, writing code, or answering questions with impressive fluency. 

The lecture illustrates this with example chatbot exchanges that solve step-by-step age puzzles, a family-relationship riddle, a logical-conclusion puzzle, and an apple-counting question — showing the model reasoning through each step to the correct answer. 

#### **...but still far from human-level understanding** 

However, we're still far from reaching a point where AI tools can understand, communicate, and act with the same nuance and sensitivity of a human and, critically, understand the meaning behind it. 

Related headlines shown: "ChatGPT just passed the Turing test. But that doesn't mean AI is now as smart as humans" (April 2025), "LLMs Are Not Reasoning—They're Just Really Good at Planning", and "I Think Therefore I am: No, LLMs Cannot Reason". 

#### **The AI Universe** 

A visual map called "The AI Universe" situates Artificial Intelligence as the outer sphere, containing Machine Learning, which contains Neural Networks, which contains Deep Learning, which contains Generative AI at its core. Surrounding topics include Planning and Scheduling, Natural Language Processing, Computer Vision, Expert Systems, Robotics, Automated Reasoning, Fuzzy Logic, Speech Recognition, AI Ethics, Cognitive Computing, Knowledge Representation, Dimensionality Reduction, Unsupervised Learning, Semi-Supervised Learning, Reinforcement Learning, Classification, Regression, Clustering, Decision Trees, Support Vector Machines, Ensemble Learning, Feature Engineering, Perceptrons, Multi-Layer Perceptron (MLP), Convolutional Neural Networks (CNNs), Long Short-Term Memory (LSTM), Recurrent Neural Networks (RNN), Self-Organizing Maps (SOMs), Generative Adversarial Networks (GAN), Deep Neural Networks (DNNs), Deep Convolutional Neural Networks, Transfer Learning, Deep Belief Networks (DBNs), Deep Reinforcement Learning, Capsule Networks, Language Modeling, Transfer Learning, Transformer Architecture, Self-attention Mechanism, Natural Language Understanding, Text Generation, Summarization, Dialogue Systems, and Attention Mechanisms. 

## **3 · How Do Intelligent Systems Learn?** 

#### **_Human learning_** 

We learn by observing and relating. We learn by seeing patterns in the world. 

Things don't have meaning in isolation. Meaning comes from relationships/connections that we, as humans, establish. 

The lecture uses the concept of a "teacher" as a worked example: 

_A teacher can be defined as: a person who explains concepts, interacts with students, and helps others learn._ **<mark>— Worked example</mark>** 

We learn what a teacher is by observing them in different contexts. When we learn the concept of "teacher", we connect it to all the observations we've made in different contexts. The concept becomes richer as we link related ideas, such as classrooms and students asking questions. 

#### **_AI learning_** 

AI learns in a similar way. Not by memorizing rules, but by finding patterns and relationships in data (observations of the world: images, text, sounds). 

An AI learns the concept of "teacher" by seeing many examples of a teacher. 

## **4 · Enter Machine Learning** 

#### **_The Machine Learning Universe_** 

A mind-map groups Machine Learning into three broad branches, each linked to real-world applications: 

- Unsupervised Learning → Dimensionality Reduction (meaningful compression, big data visualisation, structure discovery, feature elicitation) and Clustering (recommender systems, targeted marketing, customer segmentation). 

- Supervised Learning → Classification (image classification, identity fraud detection, customer retention, diagnostics) and Regression (advertising popularity prediction, weather forecasting, market forecasting, population growth prediction, estimating life expectancy). 

- Reinforcement Learning → real-time decisions, game AI, robot navigation, skill acquisition, learning tasks. 

#### **_Types of Machine Learning — overview diagram_** 

Machine Learning splits into three main branches: Supervised Learning (model training with labelled data), Unsupervised Learning (model training with unlabelled data), and Reinforcement Learning (the model takes actions in the environment, then receives state updates and feedback). Supervised learning further splits into Classification and Regression; unsupervised learning includes Clustering. 

- Supervised learning: a batch of text documents is tagged or annotated with examples. These documents are used to "train" a statistical model, which is then given un-tagged text to label. 

- Unsupervised learning: a batch of text documents is provided without any tags or annotations. The model analyzes the documents to discover patterns or structures in the data on its own, without being told in advance what to look for. 

- Reinforcement learning: the model generates text and learns by trial and error, getting rewarded for good outputs and penalized for bad ones. Over time, it learns to adjust its behavior to maximize the total reward. 

#### **_Supervised Learning_** 

In supervised machine learning, a batch of text documents are tagged or annotated with examples. Each input comes with a corresponding correct output. These documents are used to "train" a statistical model, which it then uses to make accurate predictions on new data. 

_The process is like a teacher guiding a student, hence the term "supervised" learning._ 

**<mark>— Analogy used in the lecture</mark>** 

Supervised learning can be further classified into two problems: Classification and Regression. 

#### **_Supervised Learning — Classification_** 

Classification assigns predefined labels to a given text input. The goal is to predict a discrete category from text. Examples given: 

- Spam vs. not spam 

- Sentiment: positive / neutral / negative 

- Topic classification (e.g., sports, politics, tech) 

#### **_Supervised Learning — Regression_** 

Regression predicts a continuous value based on text input. The goal is to model a numeric outcome rather than a label. Examples given: 

- Instead of classifying as positive, neutral, or negative, it can predict a sentiment score (e.g., 4.2 out of 5) 

- Predicting how difficult a text is to read (e.g., Flesch-Kincaid grade level) 

- From social media or article text, predicting the number of likes 

- From the review text, regressing a numerical rating. Input: "The product was okay but broke in a week". Output: 2.5 stars 

#### **_Supervised Learning — Algorithms_** 

The lecture introduces six classic supervised-learning algorithms, each with a short description: 

- Decision Trees — a supervised learning algorithm used to classify and predict data based on a series of decisions made in the form of a tree. It is an effective method for classifying texts into specific categories using an intuitive rule-based approach. Less common in NLP than in tabular data, but useful for explainability. 

- Random Forest — a supervised learning algorithm that combines multiple decision trees to improve accuracy and avoid overfitting. Particularly useful in classifying large text datasets due to its ability to handle multiple features. 

- Naive Bayes — a probabilistic classification algorithm used in NLP to classify texts, which assumes that all text features are independent of each other. Despite its simplicity, it has proven very effective in text classification due to its efficiency in handling large datasets. 

- Support Vector Machines (SVM) — a supervised learning algorithm that searches for the best separation between different categories in a high-dimensional feature space. Effective in text classification due to its ability to separate complex data into different categories. 

- Logistic Regression — a supervised learning algorithm used to classify texts and predict the probability that a given input belongs to one of the output categories. Unlike linear regression (which predicts continuous values), it predicts the probability that an input belongs to a specific class, using the sigmoid function to convert inputs into a value between 0 and 1. 

- K-Nearest Neighbors (KNN) — a supervised machine learning algorithm generally used for classification. It works by finding the "k" closest data points (neighbors) to a given input and makes a prediction based on the majority class. A vote is provided by the k closest neighbours, calculated using distance measures such as Euclidean distance. 

The lecture's own comparison table summarises all six algorithms side by side: 

|**Algorithm**|**Type**|**Strengths**|**Weaknesses**|**When to Use**|
|---|---|---|---|---|
|**Decision Trees**|Non-linear, interpretable|Easy to interpret; handles non-linear<br>features; no need for feature scaling|Prone to overfitting; unstable with small<br>changes in data|Small datasets; need for<br>interpretability|
|**Random Forest**|Ensemble (trees)|Reduces overfitting; good accuracy;<br>handles large feature sets well|Less interpretable; slower than single<br>trees|Text classification with<br>noisy/imbalanced data|
|**Naive Bayes**|Probabilistic|Very fast; simple; works well with<br>high-dimensional, sparse data like<br>text|Assumes feature independence (often<br>false); less expressive|Baseline for spam detection,<br>sentiment, short text<br>classification|
|**SVM (Support**<br>**Vector Machine)**|Margin-based classifier|High accuracy in high-dimensional<br>space; effective with sparse data|Slower on large datasets; harder to<br>interpret|Binary classification tasks<br>(e.g., sentiment, spam);<br>small-medium datasets|
|**Logistic Regression**|Linear classifier|Simple and fast; probabilistic output;<br>easy to regularize|Linear decision boundary; weaker on<br>complex patterns|Most general NLP tasks with<br>linearly separable features|
|**KNN (K-Nearest**<br>**Neighbors)**|Instance-based|No training phase; intuitive; good<br>with few examples|Slow at inference; sensitive to irrelevant<br>features; memory-intensive|Small-scale tasks; baselines;<br>few-shot text classification|



#### **_Unsupervised Learning_** 

In unsupervised machine learning, a batch of text documents is provided without any tags or annotations. The model analyzes the documents to discover patterns or structures in the data on its own, such as grouping similar texts (clustering) and identifying topics (topic modeling), without being told in advance what to look for. 

Unlike supervised learning, there's no explicit target variable; the goal is to discover hidden relationships or groupings in the data. 

#### **_Unsupervised Learning — Algorithms_** 

- Text Clustering — a process of grouping the most similar articles, tweets, reviews, and documents together. Each group is known as a cluster; documents within a cluster are similar, and documents in different clusters are dissimilar. Various clustering techniques exist, such as K-Means, DBSCAN, or hierarchical clustering. 

- Topic Modeling — an unsupervised NLP technique used to discover the hidden thematic structure in a collection of texts. It assumes that each document is a mixture of topics, and each topic is a distribution over words. LDA is the most widely used topic modeling algorithm — it assumes that every document is a distribution of topics and every topic is a distribution of words. 

#### **_Reinforcement Learning_** 

In reinforcement learning, the model generates text and learns by trial and error, getting rewarded for good outputs and penalized for bad ones. Over time, it learns to adjust its behavior to maximize the total reward — for example, by optimizing the quality of generated responses in a dialogue system based on human feedback. 

#### **_Reinforcement Learning — RLHF_** 

RLHF (Reinforcement Learning from Human Feedback) is a type of reinforcement learning where the model learns to generate better responses by optimizing for human preferences. The goal is to align model outputs with human values, helpfulness, and safety. 

In the case of ChatGPT, after pretraining and supervised fine-tuning, the model is further refined using feedback from human annotators who rate multiple model responses. A reward model is trained from this feedback, and then used to guide the language model through reinforcement learning. 

## **Generative AI** 

#### **_Discriminative vs Generative Models_** 

Machine learning models can be broadly categorized into two types: 

- Discriminative Models focus on classification or prediction by learning the relationship between data features and labels (in supervised learning). 

- Generative Models, in contrast, learn the data's distribution to create new data that resembles the data they were trained on. 

A worked example given: a discriminative technique classifies a picture of an animal ("classify as a dog or a cat" → output: DOG), while a generative technique generates a new dog image from the same input. 

#### **_Discriminative vs Generative — detailed comparison_** 

|**Aspect**|**Discriminative AI**|**Generative AI**|
|---|---|---|
|**Task Specificity**|Suitable for high-stakes applications like disease diagnosis, fraud detection,<br>and credit risk assessment where precision is critical.|Ideal for creative tasks like generating images, text, music, or<br>video.|
|**Data Availability**|Requires a large amount of labeled data and may overfit on small datasets,<br>leading to poor generalization.|Often pretrained on massive datasets and can generate diverse<br>outputs with minimal input, suitable for scarce data.|
|**Model Performance**|Excels in tasks requiring precise decision boundaries or well-understood<br>relationships between data points.|Performs well in unconstrained tasks needing creativity and<br>flexibility.|
|**Model Explainability**|Generally easier to interpret due to its focus on decision boundaries.<br>Suitable when model explainability is crucial.|Often harder to explain due to the complexity of data generation<br>and reliance on understanding data distribution.|
|**Model Complexity**|Requires less computational power, as it focuses on direct predictions from<br>inputs.|Demands more resources to capture intricate hidden relationships<br>and to model both inputs and outputs.|
|**Examples**|Logistic regression, decision trees, SVMs, neural network classifiers.|ChatGPT, GPT-4, and other large language models (LLMs) used for<br>text generation and completion.|



#### **_What Generative AI can produce_** 

It can generate text, images, or other media through the use of generative models. The lecture highlights four examples: 

- Generate text with ChatGPT 

- Generate images with DALL·E 

- Generate audio with Meta Audiocraft 

- Generate video with Synthesia 

**_Focus of this course: Text -_** Here we will focus on text: unstructured text input is processed by a Language AI, which can produce text output (generative modeling), embeddings (numeric values), or classification (identifying targets). 

#### **_Text Generation — the basics: ELIZA_** 

ELIZA, created in 1965 by MIT's Joseph Weizenbaum, was one of the first chatbot programs. It uses pattern matching and simple scripts to simulate conversation. Its most famous script, "DOCTOR," mimics a Rogerian psychotherapist by rephrasing user statements as questions, creating the illusion of understanding. 

#### **_ELIZA and anthropomorphism_** 

- The creator of ELIZA was concerned about its anthropomorphism. 

- Anthropomorphism in AI: attributing human-like qualities (emotions, intentions, consciousness) to machines or algorithms. 

- AI lacks these human traits, despite how it may appear. 

- Joseph Weizenbaum spent much of his time afterward clarifying that ELIZA wasn't truly intelligent. 

