# JordanLens AI

**Tourism review analytics for Jordan using NLP, sentiment classification, and aspect-level analysis.**

JordanLens AI is an academic research prototype that explores how visitor reviews can be analysed to understand sentiment and recurring tourism topics across six Jordanian destinations: Amman, Aqaba, Dead Sea, Jerash, Petra, and Wadi Rum.

> **Project status:** This repository contains a Flask-backed analytics demo, a static HTML dashboard, precomputed research outputs, and notebooks describing the experiments. It is not a production service. The Flask API reads saved CSV outputs; it does **not** load the trained DistilBERT checkpoint or perform live model inference.

## What it does

- Summarises 995 processed review records across six destinations.
- Displays dataset sentiment proportions and saved test-set predictions.
- Presents destination-level sentiment summaries.
- Explores eight review aspects using keyword matching and VADER polarity scoring.
- Provides a guided question interface that samples records from the saved datasets.
- Includes notebooks for the DistilBERT sentiment experiment and the keyword/VADER ABSA pipeline.

## Dashboard preview

The dashboard includes Home, Dashboard, Places Insights, ABSA Insights, Guided Chatbot, and Methodology sections. It is served locally by Flask and uses Tailwind CSS and Chart.js from their public CDNs.

## Run locally

### 1. Requirements

- Python 3.10 or newer (Python 3.11 is also suitable)
- pip
- Internet access for the frontend CDNs when using the dashboard

### 2. Create an environment and install the dashboard dependencies

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Start the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser. The dashboard and API are served from the same local Flask application.

### API endpoints

- `GET /api/health` — local API health check
- `GET /api/dashboard` — summary counts and saved prediction accuracy
- `GET /api/chatbot?place=Petra&q_type=1` — a guided dataset query

Supported `q_type` values: `1` positive review sample, `2` negative review sample, `3` place sentiment summary, `4` Hospitality ABSA sample, and `5` Prices ABSA sample.

## Research workflow

1. Review records are loaded from the processed dataset.
2. Sentiment labels are mapped to three categories.
3. A stratified 80/20 split is created.
4. The training split is upsampled to balance the three classes.
5. `distilbert-base-uncased` is fine-tuned for three-class sentiment classification.
6. A separate ABSA notebook uses keyword-based aspect detection and VADER sentence polarity.
7. The saved CSV outputs feed the Flask dashboard and guided chatbot.

See:

- [`docs/DATASET_AND_METHODS.md`](docs/DATASET_AND_METHODS.md)
- [`docs/MODEL_EVALUATION.md`](docs/MODEL_EVALUATION.md)

## Important research limitations

- The 995 sentiment labels in the processed dataset map directly to star ratings: ratings 1–2 are negative, 3 is neutral, and 4–5 are positive. They are rating-derived labels, not independently human-annotated sentiment labels.
- The class distribution is imbalanced: 84.2% positive, 8.1% negative, and 7.6% neutral.
- The exported prediction CSV yields 87.9% accuracy, but its neutral-class F1 is 0.00. Accuracy alone therefore overstates the model's usefulness across all classes.
- The saved prediction export and the final metrics stored in the training notebook do not match exactly (87.9% vs. 86.9%). They should be reconciled by rerunning evaluation and exporting predictions from the same model checkpoint before presenting one canonical result.
- The current ABSA pipeline is heuristic: keyword matching identifies aspects and VADER scores sentence sentiment. It is not a fine-tuned aspect-extraction model.
- No trained model checkpoint is included, so the app cannot classify new reviews.
- Dataset source records identify Tripadvisor, but the archive does not include source URLs, collection dates, terms, or a dataset redistribution licence. Keep this repository private until the right to redistribute the review text has been confirmed.

## Repository structure

```text
JordanLens-AI/
├── app.py
├── requirements.txt
├── requirements-ml.txt
├── frontend/
│   ├── index.html
│   └── assets/jordanlens-ai-logo.png
├── data/processed/
│   ├── original_clean_jordan_dataset.csv
│   ├── bert_original_test_predictions.csv
│   └── absa_results.csv
├── notebooks/
│   ├── 01_distilbert_sentiment_training.ipynb
│   └── 02_keyword_vader_absa.ipynb
├── docs/
│   ├── DATASET_AND_METHODS.md
│   └── MODEL_EVALUATION.md
└── tests/
    └── test_data_integrity.py
```

## Scope

This is a research and portfolio demonstration. It should not be used as an authoritative tourism ranking or policy decision system without improved data provenance, independent annotation, stronger minority-class evaluation, and external validation.
