"""
Scikit-Learn NLP Pipeline Modul fuer Twitter Sentiment Analysis.
Beinhaltet spezialisierte Tweet-Bereinigung, TweetTokenizer (Erhaltung von Emoticons),
Stemming und TF-IDF Vektorisierung mit N-Grammen.
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer


# Globale Ressourcen initialisieren
_STEMMER = PorterStemmer()
try:
    _STOPWORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    _STOPWORDS = set(stopwords.words("english"))

_TOKENIZER = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)

# Liste bekannter Emoticons, die keinesfalls als Satzzeichen geloescht werden duerfen
_EMOTICONS = {
    ":)", ":-)", ":d", ";)", ":-d", ":p", ":-p", "<3",
    ":(", ":-(", ":'(", ":/", ":-/", ">:(", "d:"
}


def tokenize_tweet(tweet: str) -> list:
    """
    Spezialisierte Tokenisierungsfunktion fuer Tweets:
    1. Entfernt Boersenticker ($AAPL), alte RT-Kuerzel und Links (http/https).
    2. Entfernt Hashtag-Symbole (#happy -> happy).
    3. Nutzt TweetTokenizer (entfernt @mentions, verkuerzt 'sooooo' -> 'soo').
    4. Bewahrt Emoticons (:), :() und filtert stopwords & reine Satzzeichen.
    5. Fuehrt Stemming durch.
    """
    if not isinstance(tweet, str):
        return []

    # 1. Regex-Bereinigung
    tweet = re.sub(r"\$\w*", "", tweet)
    tweet = re.sub(r"^RT[\s]+", "", tweet)
    tweet = re.sub(r"https?://\S+", "", tweet)
    tweet = re.sub(r"#", "", tweet)

    # 2. TweetTokenizer
    tokens = _TOKENIZER.tokenize(tweet)

    # 3. Filterung & Stemming
    clean_tokens = []
    for word in tokens:
        word_lower = word.lower()
        if word_lower in _EMOTICONS:
            clean_tokens.append(word_lower)
        elif word_lower not in _STOPWORDS and word not in string.punctuation and len(word) > 1:
            clean_tokens.append(_STEMMER.stem(word_lower))

    return clean_tokens


def build_sentiment_pipeline(classifier=None) -> Pipeline:
    """
    Erstellt die vollstaendige leckagefreie NLP-Pipeline:
    Roher Tweet -> TweetTokenizer & TF-IDF (Unigramme + Bigramme) -> Klassifikator
    """
    if classifier is None:
        classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)

    tfidf = TfidfVectorizer(
        tokenizer=tokenize_tweet,
        token_pattern=None,  # Notwendig, wenn benutzerdefinierter Tokenizer genutzt wird
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    pipeline = Pipeline(steps=[
        ("tfidf", tfidf),
        ("classifier", classifier)
    ])
    return pipeline


def get_feature_names(fitted_pipeline) -> list:
    """Gibt die extrahierten TF-IDF Vokabular-Features zurueck."""
    tfidf = fitted_pipeline.named_steps["tfidf"]
    return list(tfidf.get_feature_names_out())
