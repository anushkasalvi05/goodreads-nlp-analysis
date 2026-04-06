import pandas as pd
import numpy as np
import re


def load_data(path):
    df = pd.read_csv(path, on_bad_lines='skip', encoding='utf-8')
    return df


def clean_data(df):
    # Standardize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('-', '_')

    # Drop missing critical fields
    df.dropna(subset=['title', 'authors'], inplace=True)

    # Convert numeric columns
    numeric_cols = ['average_rating', 'num_pages', 'ratings_count', 'text_reviews_count']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Filter realistic values
    df = df[df['average_rating'].between(1, 5)]
    df = df[df['ratings_count'] > 0]
    df = df[df['num_pages'] > 0]

    # Clean title
    df['title_clean'] = df['title'].apply(
        lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', str(x)).strip())

    # Book length category
    df['length_category'] = pd.cut(
        df['num_pages'],
        bins=[0, 100, 300, 500, 1000, 10000],
        labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long']
    )

    # Popularity tier
    df['popularity_tier'] = pd.cut(
        df['ratings_count'],
        bins=[0, 1000, 10000, 100000, 1000000, df['ratings_count'].max()],
        labels=['Unknown', 'Niche', 'Popular', 'Very Popular', 'Bestseller']
    )
    return df