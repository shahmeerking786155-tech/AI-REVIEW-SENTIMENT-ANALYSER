# AI Review Sentiment Analyzer

A Streamlit app that classifies reviews into Positive, Negative, and Neutral.

## 1. Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Train the model

A small demonstration dataset is included at `data/reviews.csv`.

```powershell
python scripts/train_model.py
```

This creates `models/sentiment_model.json`.

## 3. Run the app

```powershell
streamlit run frontend/app.py
```

Open the local URL shown in the terminal, usually http://localhost:8501.

## 4. Use your own dataset

Prepare a CSV with two columns named exactly `review` and `sentiment`.
Allowed sentiment values: `Positive`, `Negative`, `Neutral`.
Replace `data/reviews.csv`, then run the training command again.

The included sample dataset is tiny and only for demonstrating the app. It is not a production-quality model.
