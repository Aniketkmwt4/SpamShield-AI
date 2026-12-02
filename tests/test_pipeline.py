"""Automated verification tests for SpamShield AI."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from src.data_preprocessing import clean_dataset, clean_text, load_raw_dataset
from src.predict import load_trained_model, predict_batch, predict_message


class SpamShieldTests(unittest.TestCase):
    """Verify dataset, trained model persistence, predictions, and reports."""

    def test_clean_text_preserves_signals(self) -> None:
        raw = "FREE!! Visit https://promo.example.com or email win@test.com for £500   NOW!"
        cleaned = clean_text(raw)
        self.assertIn("url", cleaned)
        self.assertIn("email", cleaned)
        self.assertIn("currency", cleaned)
        self.assertEqual(cleaned, cleaned.lower())
        self.assertNotIn("  ", cleaned)

    def test_dataset_loads_and_cleans(self) -> None:
        df_raw = load_raw_dataset(Path("data/spam.csv"))
        df_clean, stats = clean_dataset(df_raw)
        self.assertGreater(stats["total_messages"], 4000)
        self.assertEqual(set(df_clean["label"].unique()), {"ham", "spam"})
        self.assertEqual(df_clean["message"].isna().sum(), 0)

    def test_artifacts_and_metrics_exist(self) -> None:
        self.assertTrue(Path("models/best_model.pkl").is_file())
        metrics_path = Path("reports/model_metrics.json")
        self.assertTrue(metrics_path.is_file())
        self.assertTrue(Path("reports/confusion_matrix.png").is_file())
        self.assertTrue(Path("reports/model_comparison.png").is_file())

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(len(metrics["validation_results"]), 3)
        self.assertIn(
            metrics["selected_model_name"],
            {"Multinomial Naive Bayes", "Logistic Regression", "Linear SVM (LinearSVC)"},
        )
        self.assertGreater(metrics["test_results"]["f1_score"], 0.80)

    def test_single_predictions_and_empty_input(self) -> None:
        model = load_trained_model()
        spam_res = predict_message(
            "CONGRATULATIONS! You won a FREE £1000 cash prize! Call 09061701461 to claim NOW!",
            model=model,
        )
        self.assertEqual(spam_res["display_label"], "SPAM")

        ham_res = predict_message(
            "Hey, are we meeting at the college library after class at 4 pm?",
            model=model,
        )
        self.assertEqual(ham_res["display_label"], "HAM")

        with self.assertRaises(ValueError):
            predict_message("   ", model=model)

    def test_batch_prediction_handles_empty_rows(self) -> None:
        model = load_trained_model()
        series = pd.Series(
            [
                "WINNER! Claim your free voucher at http://example.com now!",
                "I will call you once I get home.",
                "   ",
                None,
            ]
        )
        out = predict_batch(series, model=model)
        self.assertEqual(len(out), 4)
        self.assertEqual(out.loc[0, "prediction"], "SPAM")
        self.assertEqual(out.loc[1, "prediction"], "HAM")
        self.assertEqual(out.loc[2, "prediction"], "EMPTY_INPUT")
        self.assertEqual(out.loc[3, "prediction"], "EMPTY_INPUT")


if __name__ == "__main__":
    unittest.main()
