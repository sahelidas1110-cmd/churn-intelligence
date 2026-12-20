import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

# Project and model artifact paths

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
MODEL_PATH = MODEL_DIR / "class_weighted_ann.keras"
THRESHOLD_PATH = MODEL_DIR / "classification_threshold.json"


def load_model_artifacts():
    """Load the fitted preprocessor, trained ANN, and classification threshold."""

    required_files = [
        PREPROCESSOR_PATH,
        MODEL_PATH,
        THRESHOLD_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Required model artifact not found: {file_path}")

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    model = keras.models.load_model(MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold = json.load(file)["threshold"]

    return preprocessor, model, threshold


def predict_churn(
    customer_data: pd.DataFrame,
    preprocessor,
    model,
    threshold: float,
) -> dict:
    """Predict customer churn using the trained ANN."""

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError("customer_data must be a pandas DataFrame.")

    if customer_data.empty:
        raise ValueError("customer_data cannot be empty.")

    required_features = preprocessor.feature_names_in_.tolist()

    missing_features = [
        feature for feature in required_features if feature not in customer_data.columns
    ]

    if missing_features:
        raise ValueError(f"Missing required customer features: {missing_features}")

    unexpected_features = [
        feature for feature in customer_data.columns if feature not in required_features
    ]

    if unexpected_features:
        raise ValueError(f"Unexpected customer features: {unexpected_features}")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number between 0 and 1.")

    transformed_data = preprocessor.transform(customer_data)

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    probabilities = model.predict(
        transformed_data,
        verbose=0,
    ).ravel()

    results = []

    for probability in probabilities:
        prediction = int(probability >= threshold)

        results.append(
            {
                "churn_probability": float(probability),
                "predicted_churn": "Yes" if prediction == 1 else "No",
            }
        )

    return {"predictions": results}
