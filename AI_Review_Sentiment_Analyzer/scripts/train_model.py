import json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "reviews.csv"
MODEL_PATH = ROOT / "models" / "sentiment_model.json"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"review", "sentiment"}
    if not required.issubset(df.columns):
        raise ValueError(
            "CSV must contain columns named 'review' and 'sentiment'. "
            f"Found: {df.columns.tolist()}"
        )

    df = df[["review", "sentiment"]].dropna()
    df["review"] = df["review"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()
    df = df[df["review"] != ""]
    df = df[df["sentiment"].isin(["Positive", "Negative", "Neutral"])]

    if df["sentiment"].nunique() < 2:
        raise ValueError("Need at least two sentiment classes to train.")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["review"], df["sentiment"],
        test_size=0.25, random_state=42, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english",
        max_features=10000, ngram_range=(1, 2)
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    classifier = LogisticRegression(max_iter=1000, solver="lbfgs")
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.3f}")
    print(classification_report(y_test, predictions, zero_division=0))

    mode = "binary" if len(classifier.classes_) == 2 else "multinomial"
    data = {
        "project": "AI Review Sentiment Analyzer",
        "version": "1.0",
        "vectorizer": {
            "vocabulary": vectorizer.vocabulary_,
            "idf": vectorizer.idf_.tolist(),
            "config": {
                "lowercase": vectorizer.lowercase,
                "stop_words": vectorizer.stop_words,
                "ngram_range": list(vectorizer.ngram_range),
                "norm": vectorizer.norm,
                "use_idf": vectorizer.use_idf,
                "smooth_idf": vectorizer.smooth_idf,
                "sublinear_tf": vectorizer.sublinear_tf,
                "token_pattern": vectorizer.token_pattern,
                "analyzer": vectorizer.analyzer,
                "strip_accents": vectorizer.strip_accents
            }
        },
        "classifier": {
            "coefficients": classifier.coef_.tolist(),
            "intercept": classifier.intercept_.tolist(),
            "classes": classifier.classes_.tolist(),
            "n_features": int(classifier.n_features_in_),
            "probability_mode": mode
        },
        "metrics": {"accuracy": float(accuracy)}
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nModel JSON saved: {MODEL_PATH}")

if __name__ == "__main__":
    main()
