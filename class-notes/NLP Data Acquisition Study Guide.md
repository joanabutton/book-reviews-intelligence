**Natural Language Processing**

**Data Acquisition**

_Study Guide_

Based on the lecture by Ricardo Campos

Executive Master in Data Science, Business Analytics and AI • Porto, Portugal, 2026

**Contents**

# **Learning Objectives**

At the end of this presentation, students should be able to:

- Identify and distinguish between structured, semi-structured, and unstructured data;
- Understand the main methods for acquiring data from images, documents, and the web;
- Be familiar with and able to apply techniques such as **Optical Character Recognition (OCR)**, **PDF data extraction**, the use of **Python libraries**, **APIs**, and **web scraping** for collecting data.

# **Class Summary**

Introduction to the data acquisition process:

- Introduction to unstructured, semi-structured and structured data types;
- Image-based data acquisition (OCR);
- Document-based data acquisition (PDFs);
- Web-based data acquisition (Python packages; APIs; Web Scraping).

# **The NLP Workflow**

Data Acquisition is the **first stage** of the full NLP workflow. The complete pipeline runs as follows:

- **1\. Data Acquisition -** gathering Unstructured and Structured Data.
- **2\. Text Processing (Text Cleaning) -** sentence splitting, tokenization, normalization.
- **3\. Text Representation (Feature Engineering) -** Bag-of-Words, TF.IDF, Word Embeddings.
- **4\. Neural NLP (Deep Learning) -** Transformers, LLMs, GPT.
- **5\. NLP Tasks -** Classification, Q&A, Translation, Summarization.
- **6\. Evaluation (Metrics) -** F1-Score, Precision, Recall.

**The seven topics of this lecture**

**1\. Where?** • **2\. Why?** • **3\. Types of Data?** • **4\. Files** • **5\. Python Packages** • **6\. APIs** • **7\. Web Scraping**

# **1\. Where Is This Data Coming From?**

Text analytics is becoming an increasingly popular task. The phenomenon came about in recent years due to the sheer amount of machine data being generated today, thanks to:

- mobile devices - internet searches
- tracking systems / RFID - automated record keeping
- sensor networks - video archives
- social networks - e-commerce

Coupled with the additional information derived by analyzing all this information, which on its own creates another enormous data set.

## **Unstructured data sources**

Unstructured data includes information stored internally, such as documents, e-mails, and customer correspondence, as well as external information sources that are important to your organization, such as tweets, blogs, YouTube videos, and satellite imagery.

**Example formats shown:** HTML • Raw Data • Apache logs • OCR from PDFs.

## **Examples of where the data comes from**

**Documents**

"In return for a loan that I have received, I promise to pay \$2,000 (this amount is called principal), plus interest, to the order of the lender. The lender is First Bank. I will make all payments under this note in the form of cash, check, or money order. I understand that the lender may transfer this note. The lender or anyone who takes this note by transfer and who is entitled . . ."

**Tweets**

# Big data is the future of data!

**E-Mails**

Hi Sam. How are you coming with the chapter on big data for the For Dummies book? It is due on Friday. - Joanne

**Log Files**

222.222.222.222- - \[08/Oct/2012:11:11:54 -0400\] "GET / HTTP/1.1" 200 10801 "<http://www.google.com/search?q=log+analyzer&ie=>.... . .

**Facebook posts**

LOL. What are you doing later? BFF

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Datasets</strong></p><ul><li>Análise da atividade parlamentar 2015-2021</li><li>PS votou mais vezes ao lado do PSD do que do BE e PCP</li><li>LXHabiData: A morada dos dados de habitação da Área Metropolitana de Lisboa</li></ul></th></tr></tbody></table></div>

# **2\. Why Are They Collecting This Data?**

From traffic patterns and music downloads to web history and medical records, data is recorded, stored, and analyzed to enable the technology and services that the world relies on every day. But what exactly is this used for?

## **A worked example - the wireless phone company**

Suppose that you work for the marketing department in a wireless phone company. You've just launched two new calling plans - Plan A and Plan B - and you are not getting the uptake you wanted on Plan A.

The unstructured text from the call center notes might give you some insight as to why this happened.

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Call center notes (unstructured text)</strong></p><ul><li>Customer XYZ called about Plan A promotion. Explained plan. Customer thinks roll-over minutes should be included.</li><li>Customer ABC called about Plan A promotion. Customer thought it was ridiculous that roll-over minutes were not in plan.</li><li>Potential called about Plan A promotion. Said that plan was expensive.</li><li>Potential called about Plan A promotion. Said that 4GB data not enough.</li><li>Customer XYT called about Plan A promotion. Said that data plan was insufficient and stupid.</li></ul></th></tr></tbody></table></div>

## **From unstructured text to structured data**

The text analytics process uses various algorithms, such as understanding sentence structure, to analyze the unstructured text and then extract information, and transform that information into structured data.

**Making Structured Data from Unstructured Text:**

| **Identifier** | **Entity** | **Issue**         | **Sentiment** |
| -------------- | ---------- | ----------------- | ------------- |
| Cust XYZ       | Plan A     | Roll-over minutes | Neutral       |
| Cust ABC       | Plan A     | Roll-over minutes | Negative      |
| XXXX           | Plan A     | Expensive         | Neutral       |
| XXXX           | Plan A     | Data plan         | Neutral       |
| Cust XYT       | Plan A     | Data plan         | Negative      |

Often, the idea behind this type of analytics is to determine who did what to whom, when, where, how, and why.

The extracted information can be used to perform a context-specific search on entities, based on the type of relationship that exists between the entities.

**Entity extraction (example fields):** documents → Name • URL • City • Country • Phone No.

# **3\. Different Types of Data**

This data can be human-generated or machine-generated.

- **Human-generated -** e.g. a person producing structured data, video, and textual data.
- **Machine-generated -** e.g. a web server producing textual data, a smart meter producing sensor data, GPS producing XML data.

Human-generated and machine-generated data can come from a variety of sources and be represented in various formats or types. The primary types of data are:

- Structured Data
- Unstructured Data
- Semi-Structured Data

## **Structured Data**

**Definition**

Structured data conforms to a data model or schema and is often stored in tabular form. It is used to capture relationships between different entities and is therefore most often stored in a relational database.

**Examples:** banking transactions, invoices, and customer records.

## **Unstructured Data**

**Definition**

Data that does not conform to a data model or data schema is known as unstructured data. It is estimated that unstructured data makes up 80% of the data within any given enterprise.

This form of data is either textual or binary and often conveyed via files that are self-contained and non-relational. A text file may contain the contents of various tweets or blog postings. Binary files are often media files that contain image, audio or video data.

Basically, unstructured data is the data we can't easily store and index in traditional formats or databases and includes email conversations, social media posts, video content, photos, voice recordings, sounds, etc.

In most businesses there are already huge amounts of text or word-based data in the form of documents, reports, internal and external communication, customer communication, emails, websites, social media updates, blog.

And while all those words are structured to make sense to a human being, they are unstructured from an analytics perspective, as they don't fit neatly into a relational database or rows and columns of a spreadsheet. But they still present a huge opportunity if we can just figure out how to use it.

What sets unstructured data apart from structured data is that its structure is unpredictable. Some people believe that the term unstructured data is misleading because each text source may contain its own specific structure or formatting based on the software that created it. In fact, it is the content of the document that is really unstructured.

**Solution for unstructured data**

NoSQL technologies (Key-value schemas). They store key-value pairs, using unique keys for each value (to speed up searches); values can be complex objects as well (lists, tuples, serialized objects, hash tables, etc.).

## **Semi-Structured Data**

**Definition**

Semi-structured data has a defined level of structure and consistency, but is not relational in nature. This kind of data is commonly stored in files that contain text. Due to the textual nature of this data and its conformance to some level of structure, it is more easily processed than unstructured data.

**Examples:** XML data • JSON data • sensor data.

## **Data formats & Metadata**

These data types refer to the internal organization of data and are sometimes called data formats. Apart from these three fundamental data types, another important type of data in Big Data environments is metadata.

**Metadata**

Metadata provides information about a dataset's characteristics and structure. This type of data is mostly machine-generated and can be appended to data.

The tracking of metadata is crucial to Big Data processing, storage and analysis because it provides information about the pedigree of the data and its provenance during processing. Examples of metadata include:

- XML tags providing the author and creation date of a document
- Attributes providing the file size and resolution of a digital photograph

# **4\. Files**

Data can also be acquired from files, including:

- Image Files
- PDFs
- JSON

# **5\. Python Packages**

Python packages and sources can be used to acquire and clean text data. Those referenced include:

- **jusText -** used to remove "junk text" (boilerplate) when extracting content.
- Wikipedia
- Google

# **6\. APIs**

**What is an API?**

An application program interface (API) is a set of routines, protocols, and tools for building software applications. Basically, an API specifies how software components should interact.

You've probably heard of companies packaging APIs as products. For example, Weather Underground sells access to its weather data API.

When a company offers an API to their customers, it just means that they've built a set of dedicated URLs that return pure data responses - meaning the responses won't contain the kind of presentational overhead that you would expect in a graphical user interface like a website.

## **Can you make these requests with your browser?**

Often, yes. Since the actual HTTP transmission happens in text, your browser will always do the best it can to display the response.

For example, you can access GitHub's API directly with your browser without even needing an access token. Here's the JSON response you get when you visit a GitHub user's API route in your browser:

- <https://api.github.com/users/rncampos>

**Tool to visualise JSON:** JSON Crack - "Seamlessly visualize your JSON data instantly into graphs" (<https://jsoncrack.com/>).

**Video reference:** <https://youtu.be/s7wmiS2mSXY>

## **Web Archives (Initiatives)**

**80%** das páginas da Web mudam passado **1 ano**. (An initiative example: Arquivo.pt)

## **Arquivo.pt (arquivo.pt/api)**

APIs specific to Arquivo.pt that enable the full exploration of its functions:

- Arquivo.pt API (Full-text & URL search)
- Image Search API v1.1 (beta version)

### **Usage limits**

Each API has the following usage limits (thresholds); check if you are exceeding these limits if you start receiving the HTTP response status Error 429 too many requests:

| **API**                                 | **Limit**               |
| --------------------------------------- | ----------------------- |
| Arquivo.pt API (Full-text & URL search) | 250 requests per minute |
| Image Search API v1.1 (beta version)    | 400 requests per minute |
| CDX-server API (URL search)             | 250 requests per minute |
| Memento API (URL search)                | 400 requests per minute |

### **Training materials - Módulo C**

<https://sobre.arquivo.pt/pt/ajuda/formacao/modulo-c/> - "Acesso e processamento automático de informação preservada da Web (módulo C)". Materiais pedagógicos:

- **Vídeos:** API Arquivo.pt Webinário com a Câmara Municipal de Lisboa (2021); Pesquisa através da API do Arquivo.pt (2020); APIs do Arquivo.pt - Como processar informação em larga escala (2020); Ver todos os vídeos do Módulo C.
- **Slides:** API Arquivo.pt Webinário com a Câmara Municipal de Lisboa (2021); Como processar informação em larga escala (2020).
- **Tutorial:** Tutorial em Python acerca de como explorar a API do Arquivo.pt (2022).

**Tutorial (Python):** "Tutorial: como explorar o Arquivo.pt usando Python" (Julho 29, 2022; última atualização 17 de Julho de 2023) - <https://sobre.arquivo.pt/pt/tutorial-para-humanidades/>

### **Text Search**

<http://arquivo.pt/textsearch?q=porto> business school

**Default Parameters:**

- offset = 0 (first result)
- itemsPerPage = 50 (number of results)

### **Response - fields returned (JSON)**

A response contains service-level fields and a list of response items. Fields seen in the example response include:

- **Service level:** serviceName ("Arquivo.pt - the Portuguese web-archive"), linkToService (<https://arquivo.pt>), next_page, estimated_nr_results (5113959), request_parameters, offset (0), dedupValue (2), dedupField ("site"), query ("porto business school"), maxItems (50), response_items.
- **Response item:** title ("Porto Business School"), originalURL, linkToArchive, tstamp, contentLength (37787), digest, mimeType ("text/html"), encoding ("UTF-8"), date, linkToScreenshot, linkToNoFrame, linkToExtractedText, linkToMetadata, linkToOriginalFile, snippet.

**Response Item (rendered view)**

The same query in the Arquivo.pt interface ("porto business school", 1991-2023, ~5,113,959 results) returns pages such as "Católica Porto Business School" (6 Junho 2016) and "Porto Business School" (7 Agosto 2017), with Páginas / Imagens / Narrativa views.

## **Other APIs**

- <https://github.com/devpt-org/public-data-portugal>
- <https://github.com/rgllm/awesome-portugal-data>
- <https://www.newscatcherapi.com/>
- <https://www.mediacloud.org/>

# **7\. Web Scraping**

## **Data Acquisition - Crawler vs Scraper**

Data acquisition can be done by means of a browser, a crawler or a web scraper.

- **Browsers** are manual crawlers (user search through keywords or URL names);
- **Crawlers** automatically harvest all files on the web (following the links);
- **Scrapers** extract specific pieces of information (from HTML) from a source (pulling the contents displayed online and would not reach the deeper links) for further manipulation.

| **Data scraping**                                           | **Data Crawling**                        |
| ----------------------------------------------------------- | ---------------------------------------- |
| Involves extracting data from various sources including web | Refers to downloading pages from the web |
| Can be done at any scale                                    | Mostly done at a large scale             |
| Deduplication is not necessarily a part                     | Deduplication is an essential part       |
| Needs crawl agent and parser                                | Needs only crawl agent                   |

**Process diagrams**

**Web crawler:** crawler → visit all links → build list → indexing → store in database.

**Web scraping:** website → scraper → data (xml, sql, excel).

## **What is Web Scraping?**

**Definition**

"Web scraping is a computer software technique of extracting information from websites."

It focuses on the transformation of unstructured data on the web, typically in HTML format, into structured data that can be stored and analyzed in a central local database or spreadsheet.

When performing data science tasks, it's common that you want to use data found on the internet. You'll usually be able to access this data in csv format, or via an Application Programming Interface (API).

However, there are times when the data you want can only be accessed as part of a web page. In cases like this, you'll want to use a technique called web scraping to get the data from the web page into a format you can work with in your analysis.

**Pipeline:** Web sites with HTML pages & Ajax → Web Scraping Service → Structured data (HTML → CSV / XML).

## **Web Scraping - Examples**

Web Scraping can be a unique way to make money that isn't as difficult as it sounds. You can use it to buy products at the best price, sell data or create bots.

**1) Getting prices off websites**

One of the most common uses of web scraping is getting prices off websites. There are those who create web scraping programs that run everyday and return the price of a specific product, and when the price drops to a certain amount the program will automatically buy the product before it's sold out.

**Illustration:** sneakers - Jordan Air Jordan 1 Retro High "Volt Gold" (417 €); Valentino Garavani VLTN rainbow-logo high-top (618 €); Giuseppe Zanotti Blabber Craft high-top (882 €).

**2) Selling data**

There are millions of datasets online that are free and accessible to everyone. Some data is not easy to get and takes either time or a lot of work to put in a nice clean dataset. There are companies that focus on getting data that may be hard to obtain and structuring that data into a nice clean spreadsheet or dashboard that others can use at a certain cost.

**Illustration:** BigDataBall - "Materials for no-code sports data science".

**3) Creating bots**

Scraping can be used to create a bot, a technical term for a program that does a specific action. You can for instance resort to selenium to create a bot for Airbnb that allows the user to input a location and it will return all the houses that Airbnb offers at that location including the price, rating, number of guests allowed, bedrooms, beds, and baths.

## **Web Scraping - Is it Legal?**

**"Web scraping is now legal" - Tom Waterman, Jan 29, 2020**

In late 2019, the US Court of Appeals denied LinkedIn's request to prevent HiQ, an analytics company, from scraping its data.

The decision was a historic moment in the data privacy and data regulation era. It showed that any data that is publicly available and not copyrighted is fair game for web crawlers.

**But commercial use of scraped data is still limited:** The decision does not, however, grant HiQ or other web crawlers the freedom to use data obtained by scraping for unlimited commercial purposes.

**Source:** <https://medium.com/@tjwaterman99/web-scraping-is-now-legal-6bf0e5730a78>

## **Web Scraping - Courses**

"Web Scraping in Python With BeautifulSoup and Selenium 2021" - the most up to date and project based Web Scraping course in Python using BeautifulSoup and Selenium! Created by Christopher Zita.

- <https://www.udemy.com/course/web-scraping-in-python-with-beautifulsoup-and-selenium/?referralCode=939EB64B8E029FCBBDEB>

# **Ethical Principles and Legal Limitations of Web Scraping**

## **Overview**

Ethical web scraping denotes practices in web scraping that uphold the rights and interests of both data providers (website owners) and data consumers (web scrapers). Adhering to fundamental principles, ethical web scraping encompasses:

- **Respect Terms of Service:** before performing web scraping on a site, it is essential to review and respect the site's Terms of Service. Some sites explicitly prohibit the practice of scraping.
- **Limit Request Frequency:** avoid sending a large number of requests in short periods to prevent overloading the target site's server. Adhering to rate limits is crucial.
- **Identify Properly:** configure HTTP headers appropriately to clearly identify as a web scraping bot. This allows site administrators to contact if there are concerns.
- **Avoid Collection of Personal Data:** avoid collecting sensitive personal data without explicit consent. Focus on relevant data for the intended purpose.
- **Transparency and Consent:** inform users about data collection through transparent privacy policies. Obtain consent whenever necessary.
- **Do Not Degrade User Experience:** ensure that scraping does not negatively impact the user experience on the site, such as causing slowness or errors.
- **Do Not Violate Copyright Laws:** respect copyright and intellectual property laws when dealing with copyrighted data.
- **Monitor Changes in Terms of Service:** stay updated on any changes in the site's Terms of Service and adjust scraping practices as needed.

## **What are the legal issues of web scraping?**

There are some existing laws and regulations that may apply to web scraping activities depending on the context and jurisdiction. Some of these laws and regulations include (by Irfan Ahmad):

- **Data protection laws:** these laws aim to protect the privacy and security of personal data collected, processed, stored, or transferred by individuals or organizations. Examples of such laws are GDPR in EU and CCPA in California. Web scrapers should comply with these laws when scraping personal data or when operating in regions where these laws apply.
- **Copyright laws:** these laws protect the original expression of ideas in various forms of media from unauthorized copying or distribution. Web scrapers should respect the copyright ownership of the content they scrape and avoid infringing on it.
- **Computer fraud and abuse laws:** these laws prohibit unauthorized access to computer systems or networks for obtaining information or causing damage. Web scrapers should not bypass any security measures or authentication mechanisms on websites they scrape.
- **Contract laws:** these laws govern the agreements between parties that create legal obligations. Web scrapers should abide by the terms of service (TOS) or other contracts they agree to when accessing websites they scrape.

# **Appendix - Acknowledgements & Authorship**

This presentation was developed by Ricardo Campos, Assistant Professor at the University of Beira Interior (UBI) and researcher of LIAAD - INESC TEC. Part of the slides used in this presentation were adapted from presentations found on the internet and from reference bibliography:

- Daniel Gomes (Head of Arquivo.pt - the Portuguese web-archive)
- Fernando Melo (Research & Development of Arquivo.pt - the Portuguese web-archive)
- Daniel Bicho (Web crawling and system administration of Arquivo.pt - the Portuguese web-archive)
- <https://medium.freecodecamp.org/what-is-an-api-in-english-please-b880a3214a82>

**Licence:** This presentation is available under the following licence - Attribution-NonCommercial (CC BY-NC).

**How to cite:** Campos, Ricardo. (2026). Data Acquisition.

A .ppt version of this presentation can be provided upon request by sending an email to \[<ricardo.campos@ubi.pt>\].

**Author:** Ricardo Campos - \[<www.di.ubi.pt/~rcampos\>]