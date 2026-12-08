"""Konfigurasi terpusat dan fungsi utilitas murni untuk pipeline sentimen."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config" / "pipeline_config.json"
DATA_DIR = ROOT_DIR / "data"
SAMPLE_DATA_PATH = DATA_DIR / "sample" / "reviews_gojek_sample.csv"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

CLASS_ORDER = ["Positif", "Netral", "Negatif"]

STOPWORDS_ID = [
    "yang", "untuk", "pada", "ke", "para", "namun", "menurut", "antara", "dia",
    "dua", "ia", "seperti", "jika", "sehingga", "kembali", "dan", "ini", "itu",
    "di", "dari", "dengan", "adalah", "ada", "akan", "atau", "juga", "sudah",
    "saya", "aku", "kamu", "anda", "nya", "yg", "dg", "ga", "gak", "nggak",
    "aja", "saja", "bisa", "lagi", "kalau", "kalo", "sama", "jadi", "apa", "ya",
]


def load_pipeline_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Membaca konfigurasi pipeline dari berkas JSON dan variabel lingkungan.

    Args:
        config_path: Lokasi berkas JSON konfigurasi pipeline.

    Returns:
        Kamus konfigurasi dengan nilai bawaan yang aman.
    """
    defaults: dict[str, Any] = {
        "random_seed": 0,
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "num_features": 10000,
        "max_iter": 10,
        "cv_folds": 3,
        "reg_params": [0.01, 0.1, 1.0],
        "elastic_net_params": [0.0, 0.5, 1.0],
        "hdfs_namenode_host": "localhost",
        "hdfs_namenode_port": 9000,
        "hdfs_raw_path": (
            "hdfs://localhost:9000/bd_data/gojek_dataset/raw/"
            "reviews_gojek_raw.parquet"
        ),
        "hdfs_processed_path": (
            "hdfs://localhost:9000/bd_data/gojek_dataset/processed"
        ),
    }
    if config_path.is_file():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        defaults.update(loaded)

    defaults["hdfs_namenode_host"] = os.getenv(
        "HDFS_NAMENODE_HOST", defaults["hdfs_namenode_host"]
    )
    defaults["hdfs_namenode_port"] = int(
        os.getenv("HDFS_NAMENODE_PORT", defaults["hdfs_namenode_port"])
    )
    defaults["hdfs_raw_path"] = os.getenv(
        "HDFS_RAW_PATH", defaults["hdfs_raw_path"]
    )
    defaults["hdfs_processed_path"] = os.getenv(
        "HDFS_PROCESSED_PATH", defaults["hdfs_processed_path"]
    )
    defaults["random_seed"] = int(
        os.getenv("RANDOM_SEED", defaults["random_seed"])
    )
    return defaults


def clean_review_text(text: str | None) -> str:
    """Membersihkan teks ulasan menjadi huruf kecil dan spasi tunggal.

    Args:
        text: Teks ulasan mentah.

    Returns:
        Teks bersih huruf kecil tanpa tanda baca atau angka.
    """
    if not text:
        return ""
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def map_score_to_sentiment(score: int | float | None) -> str | None:
    """Memetakan skor bintang (1-5) menjadi kelas sentimen.

    Args:
        score: Rating numerik ulasan (1 sampai 5).

    Returns:
        Label 'Negatif', 'Netral', 'Positif', atau None jika tidak valid.
    """
    if score is None:
        return None
    try:
        numeric_score = int(score)
    except (TypeError, ValueError):
        return None

    if numeric_score in (1, 2):
        return "Negatif"
    if numeric_score == 3:
        return "Netral"
    if numeric_score in (4, 5):
        return "Positif"
    return None


def compute_confusion_metrics(matrix: list[list[int]]) -> dict[str, Any]:
    """Menghitung akurasi, presisi, recall, dan F1 dari matriks confusion 3x3.

    Args:
        matrix: Matriks 3x3 dengan urutan [Positif, Netral, Negatif] (baris=aktual).

    Returns:
        Kamus metrik keseluruhan dan metrik per kelas.
    """
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    accuracy = (correct / total) if total else 0.0

    per_class: dict[str, dict[str, float]] = {}
    for idx, label in enumerate(CLASS_ORDER):
        tp = matrix[idx][idx]
        actual_sum = sum(matrix[idx])
        pred_sum = sum(matrix[r][idx] for r in range(len(matrix)))
        precision = (tp / pred_sum) if pred_sum else 0.0
        recall = (tp / actual_sum) if actual_sum else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall)
            else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    macro_f1 = (
        sum(item["f1"] for item in per_class.values()) / len(CLASS_ORDER)
    )
    return {
        "total": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
