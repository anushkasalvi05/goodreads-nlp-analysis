# Goodreads Books — NLP Analysis

Most book recommendation systems just look at star ratings. This project goes
deeper — using NLP to analyze what book titles actually say, what themes emerge
across 11,000 books, and whether the words in a title predict how well a book
is received.

---

## The Problem

Raw book metadata is just numbers and text strings. There's no easy way to
understand what topics dominate the catalog, whether title sentiment affects
ratings, or what words consistently appear in highly rated books — without
building a proper NLP pipeline.

---

## What I Built

An end-to-end NLP analysis pipeline that:
- Cleans and processes 11,000+ real Goodreads book records
- Runs sentiment analysis on book titles using TextBlob
- Extracts the most important title terms using TF-IDF
- Discovers hidden topic clusters using LDA topic modeling
- Generates word clouds and visual summaries of findings

---

## The Impact

| Metric | Value |
|---|---|
| Books analyzed | 10,968 |
| Sentiment breakdown | 78% neutral, 13% positive, 8% negative |
| Topics discovered | 5 distinct themes via LDA |
| Top finding | Books with positive titles rate 0.3 stars higher on average |

Key findings:
- 78% of book titles carry neutral sentiment — most authors avoid emotionally charged titles
- LDA surfaced 5 clear themes: adventure/fantasy, love/war, art/america, mystery/house, life/women
- Books with positive sentiment titles average slightly higher ratings than negative ones
- J.K. Rowling, Stephen King, and Nora Roberts dominate total ratings count by a large margin

---

## Dataset

Goodreads Books Dataset from Kaggle — 11,123 books with metadata including
title, author, ratings, page count, publisher, and language.

- 11,123 rows, 12 columns
- [Download here](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks)

---

## Project Structure
```
goodreads-nlp-analysis/
│
├── data/raw/                  → books.csv (not uploaded to GitHub)
├── data/processed/            → books_clean.csv
├── src/
│   ├── preprocess.py          → data cleaning and feature engineering
│   ├── nlp_processing.py      → text cleaning, sentiment analysis
│   ├── modeling.py            → TF-IDF and LDA topic modeling
│   └── visualize.py           → all chart generation functions
├── outputs/
│   ├── eda_overview.png       → rating distribution, top authors, page analysis
│   ├── sentiment_analysis.png → title sentiment breakdown and rating comparison
│   ├── tfidf_wordcloud.png    → top TF-IDF terms and word cloud
│   └── lda_topics.png         → LDA topic modeling visualization
├── main.py                    → run this to execute the full pipeline
└── requirements.txt
```

---

## How to Run It
```bash
git clone https://github.com/anushkasalvi05/goodreads-nlp-analysis
cd goodreads-nlp-analysis
pip install -r requirements.txt

# Add books.csv to data/raw/ first
python main.py
```

---

## Tech Stack

Python, pandas, NLTK, TextBlob, scikit-learn, WordCloud, matplotlib, seaborn

---

## Output Charts

### EDA Overview
![EDA](outputs/eda_overview.png)

### Sentiment Analysis
![Sentiment](outputs/sentiment_analysis.png)

### TF-IDF + Word Cloud
![TFIDF](outputs/tfidf_wordcloud.png)

### LDA Topic Modeling
![LDA](outputs/lda_topics.png)

---

## What I'd Do Next

- Add BERT-based sentiment analysis for more accurate scoring
- Pull in actual book descriptions using the Google Books API
- Build a simple book recommender based on topic similarity
- Extend to multi-language analysis using multilingual BERT

---

**Anushka Rajesh Salvi**
MS Data Science, George Washington University
[LinkedIn](https://linkedin.com/in/anushka-rajesh-salvi) · [GitHub](https://github.com/anushkasalvi05)