"""Unit test inti untuk utilitas konfigurasi, pembersihan teks, dan metrik pipeline."""

from __future__ import annotations

import csv
import unittest

from src.config import (
    SAMPLE_DATA_PATH,
    clean_review_text,
    compute_confusion_metrics,
    load_pipeline_config,
    map_score_to_sentiment,
)


class TestTextPreprocessing(unittest.TestCase):
    """Menguji pembersihan regex (URL, angka panjang, simbol, slang) dan pemetaan rating."""

    def test_clean_review_text_removes_url_long_numbers_and_normalizes_slang(self) -> None:
        raw = "Mantap bgt!! Cek https://gojek.com order 123456789 yg cepat :) 👍"
        self.assertEqual(
            clean_review_text(raw),
            "mantap banget cek order yang cepat",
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
    """Menguji perhitungan metrik evaluasi dari matriks confusion 3x3."""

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


class TestRepositoryConfig(unittest.TestCase):
    """Memastikan konfigurasi pipeline dan data sampel sesuai standar arsitektur."""

    def test_pipeline_config_matches_architecture(self) -> None:
        cfg = load_pipeline_config()
        self.assertEqual(cfg["random_seed"], 0)
        self.assertEqual(cfg["ngram_n"], 2)
        self.assertEqual(cfg["max_iter"], 50)
        self.assertEqual(cfg["cv_folds"], 3)
        self.assertIn("reg_params", cfg)
        self.assertNotIn("elastic_net_params", cfg)
        self.assertAlmostEqual(cfg["train_ratio"] + cfg["test_ratio"], 1.0)
        self.assertTrue(cfg["hdfs_clean_path"].endswith("/data/clean_reviews.parquet"))
        self.assertTrue(cfg["hdfs_output_dir"].endswith("/output"))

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
