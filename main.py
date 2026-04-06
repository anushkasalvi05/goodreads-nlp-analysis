# main.py — Goodreads Books NLP Analysis
# Dataset: Goodreads Books (Kaggle)
# Goal: Clean, analyze, and extract insights from book metadata using NLP

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import re
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("[1/7] Loading data...")
df = pd.read_csv('data/raw/books.csv', on_bad_lines='skip', encoding='utf-8')
print(f"  Shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")
print(f"  Sample:\n{df.head(2)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. CLEAN DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/7] Cleaning data...")

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('-', '_')
print(f"  Columns after cleaning: {df.columns.tolist()}")

# Drop rows missing critical fields
df.dropna(subset=['title', 'authors'], inplace=True)

# Convert numeric columns safely
numeric_cols = ['average_rating', 'num_pages', 'ratings_count', 'text_reviews_count']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Filter out books with unrealistic values
df = df[df['average_rating'].between(1, 5)]
df = df[df['ratings_count'] > 0]
df = df[df['num_pages'] > 0]

# Clean title text
df['title_clean'] = df['title'].apply(lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', str(x)).strip())

# Book length category
df['length_category'] = pd.cut(
    df['num_pages'],
    bins=[0, 100, 300, 500, 1000, 10000],
    labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long']
)

# Popularity tier based on ratings count
df['popularity_tier'] = pd.cut(
    df['ratings_count'],
    bins=[0, 1000, 10000, 100000, 1000000, df['ratings_count'].max()],
    labels=['Unknown', 'Niche', 'Popular', 'Very Popular', 'Bestseller']
)

print(f"  Clean shape: {df.shape}")
print(f"  Null counts:\n{df[numeric_cols].isnull().sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. EDA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/7] Generating EDA plots...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Rating distribution
axes[0,0].hist(df['average_rating'].dropna(), bins=30, color='steelblue', edgecolor='white')
axes[0,0].set_title('Distribution of Average Ratings')
axes[0,0].set_xlabel('Average Rating')
axes[0,0].set_ylabel('Count')
axes[0,0].axvline(df['average_rating'].mean(), color='red',
                   linestyle='--', label=f"Mean: {df['average_rating'].mean():.2f}")
axes[0,0].legend()

# Top 10 most rated authors
top_authors = (df.groupby('authors')['ratings_count']
               .sum().sort_values(ascending=True).tail(10))
axes[0,1].barh(top_authors.index, top_authors.values, color='coral')
axes[0,1].set_title('Top 10 Most Rated Authors')
axes[0,1].set_xlabel('Total Ratings')

# Book length distribution
length_counts = df['length_category'].value_counts()
axes[1,0].bar(length_counts.index, length_counts.values, color='mediumseagreen')
axes[1,0].set_title('Book Length Distribution')
axes[1,0].set_xlabel('Length Category')
axes[1,0].set_ylabel('Count')

# Rating vs number of pages
sample = df.sample(min(2000, len(df)), random_state=42)
axes[1,1].scatter(sample['num_pages'], sample['average_rating'],
                  alpha=0.3, color='steelblue', s=10)
axes[1,1].set_title('Rating vs Number of Pages')
axes[1,1].set_xlabel('Number of Pages')
axes[1,1].set_ylabel('Average Rating')
axes[1,1].set_xlim(0, 2000)

plt.suptitle('Goodreads Books — EDA Overview', fontsize=14)
plt.tight_layout()
plt.savefig('outputs/eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/eda_overview.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. TEXT CLEANING FOR NLP
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/7] Cleaning text for NLP...")

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text_nlp(text):
    """Lowercase, remove punctuation, stopwords, and lemmatize."""
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

# Apply to titles
df['title_nlp'] = df['title_clean'].apply(clean_text_nlp)
print("  Text cleaning complete.")

# ─────────────────────────────────────────────────────────────────────────────
# 5. SENTIMENT ANALYSIS ON TITLES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/7] Running sentiment analysis on titles...")

def get_sentiment(text):
    """Use TextBlob to get polarity score."""
    return TextBlob(str(text)).sentiment.polarity

def classify_sentiment(score):
    if score > 0.1:  return 'positive'
    elif score < -0.1: return 'negative'
    else: return 'neutral'

df['title_polarity']  = df['title_clean'].apply(get_sentiment)
df['title_sentiment'] = df['title_polarity'].apply(classify_sentiment)

print(f"  Sentiment breakdown:\n{df['title_sentiment'].value_counts()}")

# Sentiment vs rating
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sentiment_rating = df.groupby('title_sentiment')['average_rating'].mean().sort_values()
colors = {'positive': '#4CAF50', 'neutral': '#FFC107', 'negative': '#F44336'}
axes[0].bar(sentiment_rating.index,
            sentiment_rating.values,
            color=[colors[s] for s in sentiment_rating.index])
axes[0].set_title('Average Book Rating by Title Sentiment')
axes[0].set_xlabel('Title Sentiment')
axes[0].set_ylabel('Average Rating')
axes[0].set_ylim(3.5, 4.2)

# Sentiment distribution
df['title_sentiment'].value_counts().plot(kind='pie', ax=axes[1],
    colors=['#4CAF50', '#FFC107', '#F44336'],
    autopct='%1.1f%%', startangle=140)
axes[1].set_title('Title Sentiment Distribution')
axes[1].set_ylabel('')

plt.suptitle('Sentiment Analysis of Book Titles', fontsize=13)
plt.tight_layout()
plt.savefig('outputs/sentiment_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/sentiment_analysis.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. TF-IDF — MOST IMPORTANT WORDS IN TITLES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/7] Running TF-IDF on book titles...")

# Filter out empty titles after cleaning
tfidf_df = df[df['title_nlp'].str.strip() != ''].copy()

tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
tfidf_matrix = tfidf.fit_transform(tfidf_df['title_nlp'])

# Get top terms by mean TF-IDF score
tfidf_scores = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf.get_feature_names_out()
)
top_terms = tfidf_scores.mean().sort_values(ascending=False).head(20)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart of top terms
top_terms.sort_values().plot(kind='barh', ax=axes[0], color='steelblue')
axes[0].set_title('Top 20 Terms in Book Titles (TF-IDF)')
axes[0].set_xlabel('Mean TF-IDF Score')

# Word cloud of all title words
all_titles = ' '.join(tfidf_df['title_nlp'].tolist())
wordcloud = WordCloud(width=800, height=400, background_color='white',
                      colormap='Blues', max_words=100).generate(all_titles)
axes[1].imshow(wordcloud, interpolation='bilinear')
axes[1].axis('off')
axes[1].set_title('Word Cloud — Book Titles')

plt.suptitle('TF-IDF Analysis of Book Titles', fontsize=13)
plt.tight_layout()
plt.savefig('outputs/tfidf_wordcloud.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/tfidf_wordcloud.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. TOPIC MODELING WITH LDA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7/7] Running LDA topic modeling...")

lda = LatentDirichletAllocation(n_components=5, random_state=42, max_iter=10)
lda.fit(tfidf_matrix)

print("\n  Top words per topic:")
feature_names = tfidf.get_feature_names_out()
topics = {}
for i, topic in enumerate(lda.components_):
    top_words = [feature_names[j] for j in topic.argsort()[-8:]][::-1]
    topics[f'Topic {i+1}'] = top_words
    print(f"  Topic {i+1}: {', '.join(top_words)}")

# Visualize topics
fig, axes = plt.subplots(1, 5, figsize=(18, 5))
for i, (topic_name, words) in enumerate(topics.items()):
    scores = lda.components_[i]
    top_indices = scores.argsort()[-8:][::-1]
    top_scores = scores[top_indices]
    top_words = [feature_names[j] for j in top_indices]
    axes[i].barh(top_words[::-1], top_scores[::-1], color='steelblue')
    axes[i].set_title(topic_name, fontweight='bold')
    axes[i].set_xlabel('Score')

plt.suptitle('LDA Topic Modeling — Top Terms per Topic', fontsize=13)
plt.tight_layout()
plt.savefig('outputs/lda_topics.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/lda_topics.png")

# Save processed data
df.to_csv('data/processed/books_clean.csv', index=False)
print("\n  Saved: data/processed/books_clean.csv")
print("\n✅ Pipeline complete. All outputs in outputs/")