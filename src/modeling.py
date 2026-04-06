from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import pandas as pd

def run_tfidf(texts, max_features=1000):
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    matrix = tfidf.fit_transform(texts)
    return tfidf, matrix

def get_top_tfidf_terms(tfidf, matrix, n=20):
    scores = pd.DataFrame(matrix.toarray(), columns=tfidf.get_feature_names_out())
    return scores.mean().sort_values(ascending=False).head(n)

def run_lda(matrix, n_topics=5):
    lda = LatentDirichletAllocation(n_components=n_topics,
                                     random_state=42, max_iter=10)
    lda.fit(matrix)
    return lda

def get_topics(lda, feature_names, n_words=8):
    topics = {}
    for i, topic in enumerate(lda.components_):
        top_words = [feature_names[j] for j in topic.argsort()[-n_words:]][::-1]
        topics[f'Topic {i+1}'] = top_words
    return topics