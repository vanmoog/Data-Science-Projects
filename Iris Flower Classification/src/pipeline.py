"""
Pipeline Modul fuer die Iris-Klassifikation.
Verwendet StandardScaler und ColumnTransformer zur Vermeidung von Data Leakage.
"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def build_preprocessor() -> ColumnTransformer:
    """
    Erstellt den ColumnTransformer fuer die vier metrischen Merkmale.
    StandardScaler stellt sicher, dass alle Merkmale den gleichen geometrischen Einfluss haben.
    """
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), features)
        ]
    )
    return preprocessor


def build_iris_pipeline(classifier=None) -> Pipeline:
    """
    Baut das vollstaendige Machine-Learning-Fließband:
    Rohdaten -> StandardScaler (via ColumnTransformer) -> Klassifikator
    """
    if classifier is None:
        classifier = KNeighborsClassifier(n_neighbors=5)

    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])
    return pipeline
