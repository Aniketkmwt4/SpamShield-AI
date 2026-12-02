"""Prediction utilities for loading the saved pipeline and classifying messages."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path("models/best_model.pkl")
DEFAULT_METRICS_PATH = Path("reports/model_metrics.json")


def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the saved Scikit-learn Pipeline from disk."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path.as_posix()}'. "
            "Please run `python -m src.train_model` from the project root first."
        )
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON if available."""
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def model_supports_probabilities(model: Any) -> bool:
    """Check whether the loaded model natively supports valid probability estimates."""
    return hasattr(model, "predict_proba")


def predict_message(
    message: str,
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Classify a single SMS/text message as spam or ham."""
    if message is None or not str(message).strip():
        raise ValueError("Message cannot be empty. Please enter text to classify.")

    pipeline = model if model is not None else load_trained_model(model_path)
    text_value = str(message).strip()

    predicted_label = str(pipeline.predict([text_value])[0]).lower()
    supports_proba = model_supports_probabilities(pipeline)

    spam_probability: float | None = None
    ham_probability: float | None = None
    confidence: float | None = None
    probability_note: str

    if supports_proba:
        probabilities = pipeline.predict_proba([text_value])[0]
        classes = [str(cls).lower() for cls in pipeline.classes_]
        prob_map = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
        spam_probability = round(prob_map.get("spam", 0.0), 4)
        ham_probability = round(prob_map.get("ham", 0.0), 4)
        confidence = round(prob_map.get(predicted_label, max(probabilities)), 4)
        probability_note = "Estimated class probabilities computed by the trained model."
    else:
        probability_note = (
            "Probability estimate is not displayed because the selected model (LinearSVC) "
            "does not natively output calibrated probabilities."
        )

    return {
        "label": predicted_label,
        "display_label": predicted_label.upper(),
        "is_spam": predicted_label == "spam",
        "supports_probability": supports_proba,
        "spam_probability": spam_probability,
        "ham_probability": ham_probability,
        "confidence": confidence,
        "probability_note": probability_note,
    }


def predict_batch(
    messages: Sequence[Any] | pd.Series,
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Run predictions over a sequence of messages, handling blank rows gracefully."""
    pipeline = model if model is not None else load_trained_model(model_path)
    series = pd.Series(list(messages), dtype="object")
    if series.empty:
        raise ValueError("No messages found to classify.")

    cleaned_inputs = [
        "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip()
        for val in series.tolist()
    ]
    valid_indices = [idx for idx, text in enumerate(cleaned_inputs) if len(text) > 0]

    predictions = ["EMPTY_INPUT"] * len(cleaned_inputs)
    supports_proba = model_supports_probabilities(pipeline)
    spam_probs: list[float | None] = [None] * len(cleaned_inputs)
    ham_probs: list[float | None] = [None] * len(cleaned_inputs)

    if valid_indices:
        valid_texts = [cleaned_inputs[idx] for idx in valid_indices]
        batch_preds = pipeline.predict(valid_texts)
        for pos, pred in zip(valid_indices, batch_preds):
            predictions[pos] = str(pred).upper()

        if supports_proba:
            batch_proba = pipeline.predict_proba(valid_texts)
            classes = [str(cls).lower() for cls in pipeline.classes_]
            spam_col = classes.index("spam") if "spam" in classes else None
            ham_col = classes.index("ham") if "ham" in classes else None
            for pos, probs in zip(valid_indices, batch_proba):
                if spam_col is not None:
                    spam_probs[pos] = round(float(probs[spam_col]) * 100.0, 2)
                if ham_col is not None:
                    ham_probs[pos] = round(float(probs[ham_col]) * 100.0, 2)

    result_df = pd.DataFrame(
        {
            "message": cleaned_inputs,
            "prediction": predictions,
        }
    )
    if supports_proba:
        result_df["spam_probability_pct"] = spam_probs
        result_df["ham_probability_pct"] = ham_probs

    return result_df
