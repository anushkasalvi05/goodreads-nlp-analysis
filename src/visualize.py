import matplotlib.pyplot as plt
from wordcloud import WordCloud
import numpy as np

def plot_eda(df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0,0].hist(df['average_rating'].dropna(), bins=30,
                   color='steelblue', edgecolor='white')
    axes[0,0].set_title('Distribution of Average Ratings')
    axes[0,0].set_xlabel('Average Rating')
    axes[0,0].axvline(df['average_rating'].mean(), color='red',
                      linestyle='--', label=f"Mean: {df['average_rating'].mean():.2f}")
    axes[0,0].legend()

    top_authors = (df.groupby('authors')['ratings_count']
                   .sum().sort_values(ascending=True).tail(10))
    axes[0,1].barh(top_authors.index, top_authors.values, color='coral')
    axes[0,1].set_title('Top 10 Most Rated Authors')

    length_counts = df['length_category'].value_counts()
    axes[1,0].bar(length_counts.index, length_counts.values, color='mediumseagreen')
    axes[1,0].set_title('Book Length Distribution')

    sample = df.sample(min(2000, len(df)), random_state=42)
    axes[1,1].scatter(sample['num_pages'], sample['average_rating'],
                      alpha=0.3, color='steelblue', s=10)
    axes[1,1].set_title('Rating vs Number of Pages')
    axes[1,1].set_xlim(0, 2000)

    plt.suptitle('Goodreads Books — EDA Overview', fontsize=14)
    plt.tight_layout()
    plt.savefig('outputs/eda_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: outputs/eda_overview.png")

def plot_sentiment(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {'positive': '#4CAF50', 'neutral': '#FFC107', 'negative': '#F44336'}

    sentiment_rating = df.groupby('title_sentiment')['average_rating'].mean().sort_values()
    axes[0].bar(sentiment_rating.index, sentiment_rating.values,
                color=[colors[s] for s in sentiment_rating.index])
    axes[0].set_title('Average Rating by Title Sentiment')
    axes[0].set_ylim(3.5, 4.2)

    df['title_sentiment'].value_counts().plot(kind='pie', ax=axes[1],
        colors=['#4CAF50', '#FFC107', '#F44336'],
        autopct='%1.1f%%', startangle=140)
    axes[1].set_title('Title Sentiment Distribution')
    axes[1].set_ylabel('')

    plt.tight_layout()
    plt.savefig('outputs/sentiment_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: outputs/sentiment_analysis.png")

def plot_tfidf_wordcloud(top_terms, all_titles):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    top_terms.sort_values().plot(kind='barh', ax=axes[0], color='steelblue')
    axes[0].set_title('Top 20 Terms in Book Titles (TF-IDF)')

    wordcloud = WordCloud(width=800, height=400, background_color='white',
                          colormap='Blues', max_words=100).generate(all_titles)
    axes[1].imshow(wordcloud, interpolation='bilinear')
    axes[1].axis('off')
    axes[1].set_title('Word Cloud — Book Titles')

    plt.tight_layout()
    plt.savefig('outputs/tfidf_wordcloud.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: outputs/tfidf_wordcloud.png")

def plot_lda_topics(lda, topics, feature_names):
    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    for i, (topic_name, words) in enumerate(topics.items()):
        scores = lda.components_[i]
        top_indices = scores.argsort()[-8:][::-1]
        top_scores = scores[top_indices]
        top_words = [feature_names[j] for j in top_indices]
        axes[i].barh(top_words[::-1], top_scores[::-1], color='steelblue')
        axes[i].set_title(topic_name, fontweight='bold')
    plt.suptitle('LDA Topic Modeling — Top Terms per Topic', fontsize=13)
    plt.tight_layout()
    plt.savefig('outputs/lda_topics.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: outputs/lda_topics.png")