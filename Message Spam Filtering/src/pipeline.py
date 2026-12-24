"""
Scikit-Learn NLP Pipeline Modul fuer Message Spam Filtering.
Extrahiert linguistische Metadaten (Grossschreibung, Sonderzeichen, Waehrung),
kombiniert diese mit TF-IDF N-Grammen und bindet Klassifikatoren ein.
"""

import re
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import MultinomialNB


class MessageMetadataExtractor(BaseEstimator, TransformerMixin):
    """
    Extrahiert strukturelle Text-Metadaten aus SMS-Nachrichten:
    - char_length: Gesamtzeichenlaenge
    - word_count: Anzahl Woerter
    - caps_count: Anzahl Grossbuchstaben
    - caps_ratio: Anteil Grossbuchstaben an Gesamtschrift
    - exclamations: Anzahl Ausrufezeichen
    - currency_symbols: Anzahl Waehrungszeichen ($, £, €)
    - digits_count: Anzahl Ziffern (oft in Handynummern / Preisangaben)
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Akzeptiert DataFrame oder Series
        if isinstance(X, pd.DataFrame):
            messages = X["Message"]
        else:
            messages = pd.Series(X)

        df_out = pd.DataFrame({"Message": messages})
        
        char_len = messages.apply(len)
        caps = messages.apply(lambda s: sum(1 for c in str(s) if c.isupper()))
        
        df_out["char_length"] = char_len
        df_out["word_count"] = messages.apply(lambda s: len(str(s).split()))
        df_out["caps_count"] = caps
        df_out["caps_ratio"] = caps / (char_len + 1)
        df_out["exclamations"] = messages.apply(lambda s: str(s).count("!"))
        df_out["currency_symbols"] = messages.apply(lambda s: len(re.findall(r"[\$£€]", str(s))))
        df_out["digits_count"] = messages.apply(lambda s: len(re.findall(r"\d", str(s))))
        
        return df_out


def build_preprocessor() -> ColumnTransformer:
    """
    Erstellt den kombinierten NLP-ColumnTransformer:
    1. TfidfVectorizer auf der Rohtextspalte 'Message' (Unigramme + Bigramme)
    2. MinMaxScaler auf den Metadaten-Merkmalen (haelt Werte >= 0 fuer MultinomialNB)
    """
    meta_cols = [
        "char_length",
        "word_count",
        "caps_count",
        "caps_ratio",
        "exclamations",
        "currency_symbols",
        "digits_count"
    ]

    tfidf_transformer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=3000,
        sublinear_tf=True,
        stop_words="english"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", tfidf_transformer, "Message"),
            ("meta", MinMaxScaler(), meta_cols)
        ],
        remainder="drop"
    )
    return preprocessor


def build_spam_pipeline(classifier=None) -> Pipeline:
    """
    Baut die vollstaendige leckagefreie NLP-Pipeline:
    Rohe SMS -> Feature-Extraktion -> Preprocessor (TF-IDF + Skalierung) -> Klassifikator
    """
    if classifier is None:
        classifier = MultinomialNB(alpha=0.1)

    pipeline = Pipeline(steps=[
        ("extractor", MessageMetadataExtractor()),
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])
    return pipeline


def get_feature_names(fitted_pipeline) -> list:
    """Gibt alle Feature-Namen (Text-Wortmerkmale + Metadaten) zurueck."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    text_features = list(preprocessor.named_transformers_["text"].get_feature_names_out())
    meta_features = [
        "META: char_length",
        "META: word_count",
        "META: caps_count",
        "META: caps_ratio",
        "META: exclamations",
        "META: currency_symbols",
        "META: digits_count"
    ]
    return text_features + meta_features
