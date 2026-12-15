"""
Scikit-Learn NLP Pipeline Modul fuer Cyber-Bullying Prediction.
Beinhaltet HTML-Bereinigung, TF-IDF Vektorisierung (Unigramme + Bigramme)
und Einbindung gewichteter Klassifikatoren fuer extreme Imbalance.
"""

import html
import re
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class HTMLTextCleaner(BaseEstimator, TransformerMixin):
    """
    Bereinigt Social-Media-Texte aus Web-Plattformen (Formspring):
    1. Dekodiert HTML-Entities (&#039; -> ', &quot; -> ", &amp; -> &)
    2. Entfernt HTML-Tags (<br>, <p> etc.)
    3. Normalisiert Leerzeichen und ueberfluessige Umbrueche
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            # Falls DataFrame, nimm die erste Spalte oder 'text'
            col = "text" if "text" in X.columns else X.columns[0]
            series = X[col]
        elif isinstance(X, pd.Series):
            series = X
        else:
            series = pd.Series(X)

        cleaned = series.apply(self._clean_text)
        return cleaned

    @staticmethod
    def _clean_text(text: str) -> str:
        if not isinstance(text, str):
            return ""
        # 1. HTML Entities dekodieren
        text = html.unescape(text)
        # 2. HTML Tags entfernen
        text = re.sub(r"<[^>]+>", " ", text)
        # 3. Leerzeichen normalisieren
        text = re.sub(r"\s+", " ", text).strip()
        return text.lower()


def build_cyberbullying_pipeline(classifier=None) -> Pipeline:
    """
    Erstellt die vollstaendige leckagefreie NLP-Pipeline:
    Roher Webtext -> HTML-Cleaner -> TfidfVectorizer -> Klassifikator
    Standardmaessig mit LinearSVC(class_weight='balanced') fuer das 14:1 Ungleichgewicht.
    """
    if classifier is None:
        classifier = LinearSVC(class_weight="balanced", random_state=42)

    pipeline = Pipeline(steps=[
        ("cleaner", HTMLTextCleaner()),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            stop_words="english"
        )),
        ("classifier", classifier)
    ])
    return pipeline


def get_feature_names(fitted_pipeline) -> list:
    """Gibt die extrahierten TF-IDF Wortmerkmale zurueck."""
    tfidf = fitted_pipeline.named_steps["tfidf"]
    return list(tfidf.get_feature_names_out())
