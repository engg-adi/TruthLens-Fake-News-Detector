"""TruthLens - Flask app for Fake News Detection (Vercel-ready).

Vercel looks for a top-level `app` variable, which is defined below.
"""
import csv
from pathlib import Path

import joblib
from flask import Flask, render_template, request

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "fake_news_pipeline.joblib"
DATA_PATH = ROOT / "data" / "sample_news.csv"
TMP_MODEL_PATH = Path("/tmp/fake_news_pipeline.joblib")  # /tmp is the only writable path on Vercel

app = Flask(__name__, template_folder=str(ROOT / "templates"))


def read_dataset():
    """Return (columns, rows) from the demo CSV."""
    if not DATA_PATH.exists():
        return [], []
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def train_fallback_model():
    """Train from the sample CSV if the saved model is missing or cannot be loaded."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    _, rows = read_dataset()
    texts = [r["text"] for r in rows]
    labels = [r["label"].strip().upper() for r in rows]
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.95)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(texts, labels)
    try:
        joblib.dump(pipeline, TMP_MODEL_PATH)
    except OSError:
        pass
    return pipeline


_model = None


def get_model():
    """Load the model once per server instance."""
    global _model
    if _model is None:
        for path in (MODEL_PATH, TMP_MODEL_PATH):
            if path.exists():
                try:
                    _model = joblib.load(path)
                    break
                except Exception:
                    continue
        if _model is None:
            _model = train_fallback_model()
    return _model


@app.route("/", methods=["GET", "POST"])
def index():
    columns, rows = read_dataset()
    ctx = {"article": "", "label": None, "confidence": None,
           "warning": None, "error": None, "columns": columns, "rows": rows}

    if request.method == "POST":
        article = request.form.get("article", "")
        ctx["article"] = article
        if len(article.strip()) < 20:
            ctx["warning"] = "Please enter at least 20 characters of news text."
        else:
            try:
                model = get_model()
                probabilities = model.predict_proba([article])[0]
                idx = int(probabilities.argmax())
                ctx["label"] = str(model.classes_[idx])
                ctx["confidence"] = float(probabilities[idx]) * 100
            except Exception as exc:
                ctx["error"] = f"Prediction failed: {exc}"

    return render_template("index.html", **ctx)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True)
