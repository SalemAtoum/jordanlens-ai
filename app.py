"""Local Flask API for the JordanLens AI research dashboard.

The API reads precomputed CSV outputs. It does not load or run the DistilBERT model.
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
DATA_DIR = ROOT / "data" / "processed"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")


@lru_cache(maxsize=3)
def load_csv(filename: str) -> pd.DataFrame:
    """Load one of the fixed project datasets once per process."""
    allowed = {
        "original_clean_jordan_dataset.csv",
        "bert_original_test_predictions.csv",
        "absa_results.csv",
    }
    if filename not in allowed:
        raise ValueError("Unknown project dataset.")
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required data file is missing: {path.name}")
    return pd.read_csv(path)


def normalized(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.casefold()


@app.get("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "success", "service": "JordanLens AI local API"})


@app.get("/api/dashboard")
def get_dashboard_data():
    try:
        reviews = load_csv("original_clean_jordan_dataset.csv")
        predictions = load_csv("bert_original_test_predictions.csv")

        required_reviews = {"place", "sentiment_label", "date"}
        required_predictions = {"true_sentiment", "predicted_sentiment"}
        if not required_reviews.issubset(reviews.columns):
            return jsonify({"status": "error", "message": "The processed review dataset is missing required columns."}), 500
        if not required_predictions.issubset(predictions.columns):
            return jsonify({"status": "error", "message": "The prediction export is missing required columns."}), 500
        if reviews.empty or predictions.empty:
            return jsonify({"status": "error", "message": "The project datasets are empty."}), 500

        labels = normalized(reviews["sentiment_label"])
        counts = labels.value_counts()
        total = int(counts.sum())
        distribution = {
            label: round(float(counts.get(label, 0)) / total * 100, 1)
            for label in ("positive", "negative", "neutral")
        }

        true_labels = normalized(predictions["true_sentiment"])
        predicted_labels = normalized(predictions["predicted_sentiment"])
        accuracy = round(float((true_labels == predicted_labels).mean()) * 100, 1)

        return jsonify({
            "status": "success",
            "total_reviews": int(len(reviews)),
            "places_count": int(reviews["place"].nunique()),
            "accuracy": f"{accuracy}%",
            "main_sentiment": str(counts.idxmax()).title(),
            "sentiment_dist": distribution,
            "accuracy_source": "Saved held-out prediction CSV; see docs/MODEL_EVALUATION.md for the notebook/export discrepancy and class-level metrics.",
        })
    except (OSError, ValueError, KeyError) as exc:
        app.logger.exception("Unable to build dashboard data")
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.get("/api/chatbot")
def get_chatbot_response():
    place_param = request.args.get("place", "").strip()
    q_type_raw = request.args.get("q_type", "1").strip()
    if not place_param:
        return jsonify({"status": "error", "message": "Choose a destination."}), 400
    try:
        q_type = int(q_type_raw)
    except ValueError:
        return jsonify({"status": "error", "message": "q_type must be an integer from 1 to 5."}), 400
    if q_type not in {1, 2, 3, 4, 5}:
        return jsonify({"status": "error", "message": "q_type must be between 1 and 5."}), 400

    try:
        reviews = load_csv("original_clean_jordan_dataset.csv")
        aspects = load_csv("absa_results.csv")
        if "place" not in reviews or "place" not in aspects:
            return jsonify({"status": "error", "message": "A dataset is missing its place column."}), 500

        place_lookup = {str(value).casefold(): str(value) for value in reviews["place"].dropna().unique()}
        place = place_lookup.get(place_param.casefold())
        if place is None:
            return jsonify({"status": "error", "message": "The selected destination is not in the dataset."}), 404

        review_mask = normalized(reviews["place"]) == place.casefold()
        aspect_mask = normalized(aspects["place"]) == place.casefold()
        place_reviews = reviews.loc[review_mask]
        place_aspects = aspects.loc[aspect_mask]
        labels = normalized(place_reviews["sentiment_label"])
        answer = ""

        if q_type == 1:
            samples = place_reviews.loc[labels == "positive", "review_text"].dropna().astype(str).tolist()
            answer = (f"Positive-labelled review sample for {place}:\n\n“{random.choice(samples)}”"
                      if samples else f"No positive-labelled review sample is available for {place}.")
        elif q_type == 2:
            samples = place_reviews.loc[labels == "negative", "review_text"].dropna().astype(str).tolist()
            answer = (f"Negative-labelled review sample for {place}:\n\n“{random.choice(samples)}”"
                      if samples else f"No negative-labelled review sample is available for {place}.")
        elif q_type == 3:
            total = int(len(place_reviews))
            positive = int((labels == "positive").sum())
            percentage = round(positive / total * 100, 1) if total else 0.0
            answer = f"The current dataset contains {total} review records for {place}. {percentage}% are labelled positive. These labels are rating-derived, as explained in the project documentation."
        elif q_type == 4:
            mask = (normalized(place_aspects["aspect"]) == "hospitality") & (normalized(place_aspects["predicted_sentiment"]) == "positive")
            samples = place_aspects.loc[mask, "sentence"].dropna().astype(str).tolist()
            answer = (f"Positive Hospitality sentence identified by the keyword-and-VADER ABSA pipeline for {place}:\n\n“{random.choice(samples)}”"
                      if samples else f"No positive Hospitality sentence was found for {place} in the saved ABSA results.")
        else:
            mask = normalized(place_aspects["aspect"]) == "prices"
            samples = place_aspects.loc[mask, "sentence"].dropna().astype(str).tolist()
            answer = (f"Price-related sentence identified by the keyword-and-VADER ABSA pipeline for {place}:\n\n“{random.choice(samples)}”"
                      if samples else f"No Prices aspect sentence was found for {place} in the saved ABSA results.")

        return jsonify({"status": "success", "place": place, "q_type": q_type, "answer": answer})
    except (OSError, ValueError, KeyError) as exc:
        app.logger.exception("Unable to build chatbot response")
        return jsonify({"status": "error", "message": str(exc)}), 500


if __name__ == "__main__":
    print("JordanLens AI local dashboard: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
