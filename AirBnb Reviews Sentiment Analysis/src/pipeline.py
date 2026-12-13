"""
Pipeline definition for AirBnb Reviews Sentiment Analysis.

Defines:
- Text preprocessor (cleaning, normalization, regex filtering)
- TF-IDF Vectorizer with unigrams & bigrams (1, 2)
- End-to-end Scikit-Learn Pipeline factory
"""

import re
from typing import Callable, Optional
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin


def clean_airbnb_review(text: str) -> str:
    """
    Cleans raw Airbnb review text:
    1. Lowers text.
    2. Removes HTML tags / line breaks.
    3. Keeps alphanumeric characters, basic punctuation, and contractions.
    4. Collapses excess whitespace.
    """
    if not isinstance(text, str):
        return ""
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)
    # Lowercase
    text = text.lower()
    # Normalize whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TextCleaner(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn Transformer for text cleaning."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_airbnb_review(t) for t in X]


def create_sentiment_pipeline(
    classifier: BaseEstimator,
    ngram_range: tuple = (1, 2),
    max_features: Optional[int] = 20000,
    min_df: int = 3,
    max_df: float = 0.85,
    sublinear_tf: bool = True
) -> Pipeline:
    """
    Creates an end-to-end Scikit-Learn Pipeline for 3-class sentiment analysis.

    Pipeline stages:
    1. cleaner: TextCleaner (custom regex normalizer)
    2. tfidf: TfidfVectorizer with unigram + bigram support and sublinear TF scaling
    3. classifier: Chosen ML estimator (Logistic Regression, LinearSVC, Naive Bayes)
    """
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        strip_accents=None  # Preserves international character distinctions
    )

    pipeline = Pipeline([
        ('cleaner', TextCleaner()),
        ('tfidf', vectorizer),
        ('classifier', classifier)
    ])

    return pipeline
