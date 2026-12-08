"""Unit test sederhana untuk fungsi inti pipeline sentimen Gojek."""

from __future__ import annotations

import csv
import unittest

from src.config import (
    SAMPLE_DATA_PATH,
    TABLES_DIR,
    clean_review_text,
    compute_confusion_metrics,
    load_pipeline_config,
    map_score_to_sentiment,
)


class TestTextPreprocessing(unittest.TestCase):
    """Menguji fungsi pembersihan teks dan pemetaan rating ke sentimen."""

    def test_clean_review_text_removes_punctuation_and_numbers(self) -> None:
        raw = "Mantap!! 100% Driver-nya ramah, cepat... :)"
        self.assertEqual(
            clean_review_text(raw), "mantap driver nya ramah cepat"
        )

    def test_clean_review_text_handles_empty_and_none(self) -> None:
        self.assertEqual(clean_review_text(None), "")
        self.assertEqual(clean_review_text("   12345 !!! "), "")

    def test_map_score_to_sentiment(self) -> None:
        self.assertEqual(map_score_to_sentiment(1), "Negatif")
        self.assertEqual(map_score_to_sentiment(2), "Negatif")
        self.assertEqual(map_score_to_sentiment(3), "Netral")
        self.assertEqual(map_score_to_sentiment(4), "Positif")
        self.assertEqual(map_score_to_sentiment(5), "Positif")
        self.assertIsNone(map_score_to_sentiment(0))
        self.assertIsNone(map_score_to_sentiment(None))


class TestEvaluationMetrics(unittest.TestCase):
    """Menguji perhitungan metrik evaluasi dari matriks confusion."""

    def test_compute_confusion_metrics_perfect_matrix(self) -> None:
        matrix = [
            [10, 0, 0],
            [0, 5, 0],
            [0, 0, 8],
        ]
        metrics = compute_confusion_metrics(matrix)
        self.assertEqual(metrics["total"], 23)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)

    def test_compute_confusion_metrics_matches_project_results(self) -> None:
        cm_path = TABLES_DIR / "ringkasan_confusion_matrix.csv"
        if not cm_path.is_file():
            self.skipTest("ringkasan_confusion_matrix.csv belum tersedia.")
        with cm_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        matrix = [[int(val) for val in row[1:4]] for row in rows[1:4]]
        metrics = compute_confusion_metrics(matrix)
        self.assertEqual(metrics["total"], 88347)
        self.assertAlmostEqual(metrics["accuracy"], 0.8729, places=3)


class TestRepositoryArtifacts(unittest.TestCase):
    """Memastikan konfigurasi dan sampel data mematuhi standar privasi dan skema."""

    def test_pipeline_config_has_seed_and_split(self) -> None:
        cfg = load_pipeline_config()
        self.assertEqual(cfg["random_seed"], 0)
        self.assertAlmostEqual(cfg["train_ratio"] + cfg["test_ratio"], 1.0)

    def test_sample_data_exists_and_anonymized(self) -> None:
        self.assertTrue(SAMPLE_DATA_PATH.is_file())
        with SAMPLE_DATA_PATH.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        self.assertGreaterEqual(len(rows), 100)
        self.assertIn("content", fieldnames)
        self.assertIn("score", fieldnames)
        self.assertNotIn("userName", fieldnames)
        self.assertNotIn("userImage", fieldnames)
        self.assertNotIn("reviewId", fieldnames)


if __name__ == "__main__":
    unittest.main()
