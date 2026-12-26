import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_model.json"

class SentimentPredictor:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model not found. Run: python scripts/train_model.py"
            )
        with MODEL_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)

        v = data["vectorizer"]
        config = dict(v["config"])
        config["ngram_range"] = tuple(config["ngram_range"])
        self.vectorizer = TfidfVectorizer(
            vocabulary={k: int(val) for k, val in v["vocabulary"].items()},
            **config
        )
        self.vectorizer.fixed_vocabulary_ = True
        self.vectorizer.idf_ = np.asarray(v["idf"], dtype=float)

        c = data["classifier"]
        self.coef_ = np.asarray(c["coefficients"], dtype=float)
        self.intercept_ = np.asarray(c["intercept"], dtype=float)
        self.classes_ = np.asarray(c["classes"])
        self.mode = c["probability_mode"]

    def predict(self, review):
        x = self.vectorizer.transform([str(review)])
        scores = np.asarray(x @ self.coef_.T).ravel() + self.intercept_

        if self.mode == "binary":
            p1 = 1.0 / (1.0 + np.exp(-np.clip(scores[0], -500, 500)))
            probs = np.array([1.0 - p1, p1])
        else:
            scores = scores - np.max(scores)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum()

        i = int(np.argmax(probs))
        return {
            "sentiment": str(self.classes_[i]),
            "confidence": float(probs[i]),
            "probabilities": {
                str(label): float(p)
                for label, p in zip(self.classes_, probs)
            }
        }

    def predict_many(self, reviews):
        return [self.predict(review) for review in reviews]
