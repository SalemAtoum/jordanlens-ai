import unittest
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

class JordanLensDataIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reviews = pd.read_csv(DATA / "original_clean_jordan_dataset.csv")
        cls.predictions = pd.read_csv(DATA / "bert_original_test_predictions.csv")
        cls.absa = pd.read_csv(DATA / "absa_results.csv")

    def test_review_dataset_has_expected_schema_and_size(self):
        required = {"review_id", "place", "review_text", "rating", "sentiment_label"}
        self.assertTrue(required.issubset(self.reviews.columns))
        self.assertEqual(len(self.reviews), 995)

    def test_review_dataset_has_six_destinations(self):
        self.assertEqual(self.reviews["place"].nunique(), 6)

    def test_review_labels_are_complete_and_valid(self):
        self.assertFalse(self.reviews["sentiment_label"].isna().any())
        self.assertTrue(set(self.reviews["sentiment_label"].str.lower()).issubset({"positive", "negative", "neutral"}))

    def test_prediction_export_has_expected_size_and_columns(self):
        self.assertEqual(len(self.predictions), 199)
        self.assertTrue({"true_sentiment", "predicted_sentiment"}.issubset(self.predictions.columns))

    def test_absa_export_has_expected_schema_and_aspects(self):
        self.assertEqual(len(self.absa), 2054)
        required = {"review_id", "place", "aspect", "sentence", "predicted_sentiment", "confidence_score"}
        self.assertTrue(required.issubset(self.absa.columns))
        self.assertEqual(self.absa["aspect"].nunique(), 8)

if __name__ == "__main__":
    unittest.main()
