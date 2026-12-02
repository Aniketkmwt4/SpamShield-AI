"""Model training, validation selection, and test evaluation for SpamShield AI."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_preprocessing import (
    DEFAULT_DATA_PATH,
    TextCleaner,
    clean_dataset,
    download_uci_dataset,
    load_raw_dataset,
)
from src.evaluate import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_model_comparison_plot,
)

DEFAULT_MODEL_PATH = Path("models/best_model.pkl")
DEFAULT_REPORTS_DIR = Path("reports")
RANDOM_STATE = 42

TFIDF_CONFIG: dict[str, Any] = {
    "ngram_range": (1, 2),
    "max_features": 5000,
    "min_df": 2,
    "sublinear_tf": True,
}


def build_pipeline(classifier: Any) -> Pipeline:
    """Create a fresh Scikit-learn Pipeline combining cleaning, TF-IDF, and a classifier."""
    return Pipeline(
        steps=[
            ("cleaner", TextCleaner()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=tuple(TFIDF_CONFIG["ngram_range"]),
                    max_features=int(TFIDF_CONFIG["max_features"]),
                    min_df=int(TFIDF_CONFIG["min_df"]),
                    sublinear_tf=bool(TFIDF_CONFIG["sublinear_tf"]),
                ),
            ),
            ("classifier", classifier),
        ]
    )


def get_candidate_builders(random_state: int = RANDOM_STATE) -> dict[str, Callable[[], Pipeline]]:
    """Return factory functions for the three candidate ML pipelines."""
    return {
        "Multinomial Naive Bayes": lambda: build_pipeline(MultinomialNB(alpha=1.0)),
        "Logistic Regression": lambda: build_pipeline(
            LogisticRegression(max_iter=1000, random_state=random_state)
        ),
        "Linear SVM (LinearSVC)": lambda: build_pipeline(
            LinearSVC(random_state=random_state)
        ),
    }


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    random_state: int = RANDOM_STATE,
    allow_download: bool = True,
) -> dict[str, Any]:
    """Run the full SpamShield AI training, validation selection, and test pipeline."""
    data_path = Path(data_path)
    model_path = Path(model_path)
    reports_dir = Path(reports_dir)

    if not data_path.exists() and not (data_path.parent / "SMSSpamCollection").exists():
        if not allow_download:
            raise FileNotFoundError(f"Dataset not found at '{data_path.as_posix()}'.")
        print(f"Dataset not found at '{data_path.as_posix()}'. Downloading UCI SMS Spam Collection...")
        download_uci_dataset(data_path)

    raw_df = load_raw_dataset(data_path)
    clean_df, dataset_stats = clean_dataset(raw_df)

    X = clean_df["message"]
    y = clean_df["label"]

    # Stratified 70% train / 15% validation / 15% test split.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    candidate_builders = get_candidate_builders(random_state=random_state)
    validation_results: list[dict[str, Any]] = []

    print("\n--- Validation Evaluation (70% Train / 15% Validation) ---")
    for model_name, builder in candidate_builders.items():
        pipeline = builder()
        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val)
        metrics = compute_classification_metrics(y_val, val_preds)

        row = {
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "confusion_matrix": metrics["confusion_matrix"],
            "supports_probability": bool(hasattr(pipeline, "predict_proba")),
        }
        validation_results.append(row)
        print(
            f"{model_name:26s} | Acc: {row['accuracy']:.4f} | "
            f"Prec: {row['precision']:.4f} | Rec: {row['recall']:.4f} | "
            f"F1: {row['f1_score']:.4f}"
        )

    # Select best model strictly by validation F1-score (with deterministic tie-breakers).
    best_val_row = max(
        validation_results,
        key=lambda r: (r["f1_score"], r["accuracy"], r["precision"]),
    )
    selected_model_name = best_val_row["model"]
    print(f"\nSelected Best Model (by Validation F1-score): {selected_model_name}")

    # Retrain the selected model architecture on combined Train + Validation data.
    X_train_val = pd.concat([X_train, X_val], ignore_index=True)
    y_train_val = pd.concat([y_train, y_val], ignore_index=True)

    final_pipeline = candidate_builders[selected_model_name]()
    final_pipeline.fit(X_train_val, y_train_val)

    # Evaluate once on the untouched test set.
    test_preds = final_pipeline.predict(X_test)
    test_metrics = compute_classification_metrics(y_test, test_preds)

    supports_probability = bool(hasattr(final_pipeline, "predict_proba"))
    if supports_probability:
        probability_note = (
            f"{selected_model_name} natively supports valid class probability estimates via predict_proba."
        )
    else:
        probability_note = (
            f"{selected_model_name} outputs signed decision margins rather than calibrated "
            "probabilities. Per statistical best practices, raw decision scores are not shown as "
            "percentages; use CalibratedClassifierCV if probability estimates are required."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_path = save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        reports_dir / "confusion_matrix.png",
        title=f"Test Set Confusion Matrix ({selected_model_name})",
    )
    comparison_path = save_model_comparison_plot(
        validation_results,
        reports_dir / "model_comparison.png",
        title="Validation Comparison: NB vs Logistic Regression vs LinearSVC",
    )

    vectorizer = final_pipeline.named_steps["tfidf"]
    vocabulary_size = int(len(vectorizer.vocabulary_))

    summary: dict[str, Any] = {
        "project": "SpamShield AI",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "dataset_path": data_path.as_posix(),
        "model_path": model_path.as_posix(),
        "dataset_stats": dataset_stats,
        "split_summary": {
            "train_samples": int(len(X_train)),
            "validation_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "train_val_retrain_samples": int(len(X_train_val)),
            "train_ratio": round(len(X_train) / len(clean_df), 4),
            "validation_ratio": round(len(X_val) / len(clean_df), 4),
            "test_ratio": round(len(X_test) / len(clean_df), 4),
        },
        "tfidf_config": {
            "ngram_range": list(TFIDF_CONFIG["ngram_range"]),
            "max_features": TFIDF_CONFIG["max_features"],
            "min_df": TFIDF_CONFIG["min_df"],
            "sublinear_tf": TFIDF_CONFIG["sublinear_tf"],
            "fitted_vocabulary_size": vocabulary_size,
        },
        "selection_criterion": "validation_f1_score",
        "selected_model_name": selected_model_name,
        "supports_probability": supports_probability,
        "probability_note": probability_note,
        "validation_results": validation_results,
        "test_results": {
            **test_metrics,
            "test_samples": int(len(X_test)),
        },
        "artifacts": {
            "confusion_matrix_plot": cm_path.as_posix(),
            "model_comparison_plot": comparison_path.as_posix(),
        },
    }

    metrics_path = reports_dir / "model_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Final Untouched Test Set Results ---")
    print(f"Test Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall   : {test_metrics['recall']:.4f}")
    print(f"Test F1-Score : {test_metrics['f1_score']:.4f}")
    print(f"Saved model   : {model_path.as_posix()}")
    print(f"Saved metrics : {metrics_path.as_posix()}")
    return summary


def main() -> int:
    """CLI entrypoint for `python -m src.train_model`."""
    parser = argparse.ArgumentParser(description="Train and evaluate SpamShield AI models.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH, help="Path to dataset CSV.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to save best model.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Directory for metrics and plots.")
    parser.add_argument("--no-download", action="store_true", help="Disable automatic UCI dataset download.")
    args = parser.parse_args()

    try:
        train_and_evaluate(
            data_path=args.data_path,
            model_path=args.model_path,
            reports_dir=args.reports_dir,
            allow_download=not args.no_download,
        )
        return 0
    except Exception as exc:
        print(f"Training failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
