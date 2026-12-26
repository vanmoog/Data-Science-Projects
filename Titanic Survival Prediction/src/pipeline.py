"""
Scikit-Learn Pipeline Modul.
Kapselt Preprocessing, Skalierung, Encoding und Classifier in ein wiederverwendbares Fließband.
"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from .features import TitanicFeatureEngineer


def build_preprocessor() -> ColumnTransformer:
    """
    Erstellt den ColumnTransformer, der numerische und kategoriale Features separat transformiert.
    """
    # 1. Numerische Pipeline: RobustScaler schützt vor den extremen Ausreißern bei Fare
    num_features = ["Age", "Fare", "FamilySize"]
    num_transformer = Pipeline(steps=[
        ("scaler", RobustScaler())
    ])

    # 2. Kategoriale Pipeline: Fehlende Werte auffüllen und One-Hot-Encoden
    cat_features = ["Sex", "Pclass", "Embarked", "Title"]
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    # 3. Binäre Features: Liegen bereits als 0/1 vor und können direkt durchgereicht werden
    bin_features = ["HasCabin", "IsAlone"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_features),
            ("cat", cat_transformer, cat_features),
            ("bin", "passthrough", bin_features)
        ]
    )
    return preprocessor


def build_full_pipeline(classifier=None) -> Pipeline:
    """
    Baut die vollstaendige End-to-End Pipeline:
    Rohdaten -> Feature Engineering -> Preprocessor -> Classifier
    """
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000, random_state=42)

    pipeline = Pipeline(steps=[
        ("feature_engineer", TitanicFeatureEngineer()),
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])
    return pipeline


if __name__ == "__main__":
    from .eda import load_data
    from sklearn.model_selection import train_test_split

    print("Testdurchlauf der Pipeline...")
    df = load_data()
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    # Sauberer Train-Test-Split VOR allen Transformationen
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Trainingsdaten: {X_train.shape[0]} Zeilen")
    print(f"Testdaten:      {X_test.shape[0]} Zeilen")

    # Pipeline erzeugen und fit-transform testen
    pipe = build_full_pipeline()
    pipe.fit(X_train, y_train)

    train_acc = pipe.score(X_train, y_train)
    test_acc = pipe.score(X_test, y_test)

    print(f"\nErfolgreich ausgeführt!")
    print(f"Train-Genauigkeit (Accuracy): {train_acc:.3f}")
    print(f"Test-Genauigkeit  (Accuracy): {test_acc:.3f}")
