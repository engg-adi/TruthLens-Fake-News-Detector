"""Train and save the TruthLens text-classification pipeline (no pandas needed)."""
import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sample_news.csv"
MODEL_DIR = ROOT / "models"


def load_data():
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("text") and r.get("label")]
    return [r["text"] for r in rows], [r["label"].strip().upper() for r in rows]


def main() -> None:
    texts, labels = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.95)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "fake_news_pipeline.joblib")
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "note": "Metrics use the small bundled demo dataset; use a benchmark dataset for real reporting.",
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Model saved to {MODEL_DIR / 'fake_news_pipeline.joblib'}")
    print(f"Validation accuracy: {metrics['accuracy']:.2%}")


if __name__ == "__main__":
    main()
