# TruthLens – Fake News Detector

A small NLP project: TF-IDF + Logistic Regression classifies news text as likely **FAKE** or **REAL**.
Built with Flask so it deploys on Vercel. Predictions are a demo, not fact-checks.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train.py              # optional: retrain the model
python app.py                    # open http://127.0.0.1:5000
```

## Deploy on Vercel
1. Push this folder to a **new** GitHub repo (or replace the files in the old one).
2. In Vercel: **Add New → Project**, import the repo, keep the defaults, click **Deploy**.
3. Confirm the build log shows your latest commit hash.

## Structure
```
app.py            Flask app (exports `app` for Vercel)
templates/        HTML page
src/train.py      Training script (writes models/)
data/             Demo dataset
models/           Saved pipeline + metrics
vercel.json       Bundles models/data/templates into the function
```

If you retrain with a different scikit-learn version, update the pinned version in `requirements.txt`.
