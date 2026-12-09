"""Konfigurasi terpusat dan utilitas murni untuk pipeline sentimen Gojek."""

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

CLASS_ORDER = ["Positif", "Netral", "Negatif"]
PII_COLUMNS = ["userName", "userImage", "reviewId", "replyContent", "repliedAt"]

# [SENTUHAN MANUAL] Tambahkan atau sesuaikan daftar stopwords Bahasa Indonesia di sini
# apabila ditemukan kata umum baru yang mengganggu hasil WordCloud atau fitur TF-IDF.
STOPWORDS_ID = [
    "yang", "untuk", "pada", "ke", "para", "namun", "menurut", "antara", "dia",
    "dua", "ia", "seperti", "jika", "sehingga", "kembali", "dan", "ini", "itu",
    "di", "dari", "dengan", "adalah", "ada", "akan", "atau", "juga", "sudah",
    "saya", "aku", "kamu", "anda", "nya", "yg", "dg", "ga", "gak", "nggak",
    "aja", "saja", "bisa", "lagi", "kalau", "kalo", "sama", "jadi", "apa", "ya",
    "sih", "kok", "nya", "nih", "deh", "dong", "kan", "pun", "pas", "buat",
    "banget", "bgt", "bukan", "karena", "karna", "udah", "belum", "masih",
]

# [SENTUHAN MANUAL] Kamus normalisasi kata tidak baku / singkatan sebelum tokenisasi.
SLANG_MAP = {
    "yg": "yang",
    "dg": "dengan",
    "dgn": "dengan",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "tp": "tapi",
    "krn": "karena",
    "utk": "untuk",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "klo": "kalau",
    "kalo": "kalau",
    "sy": "saya",
    "bs": "bisa",
    "apk": "aplikasi",
}

# [SENTUHAN MANUAL] Aturan pengelompokan keluhan dan saran tindakan untuk Tab 1 dasbor.
# Sesuaikan kata kunci maupun narasi rekomendasi agar relevan dengan analisis tim Anda.
COMPLAINT_CATEGORIES: list[dict[str, Any]] = [
    {
        "kategori": "Driver & Waktu Tunggu",
        "keywords": ["driver", "lama", "nunggu", "batal", "dibatalkan", "susah", "cancel", "jemput"],
        "rekomendasi": "Optimalkan alokasi mitra driver pada jam sibuk dan perketat penalti pembatalan sepihak.",
    },
    {
        "kategori": "Pembayaran & GoPay",
        "keywords": ["gopay", "saldo", "bayar", "pembayaran", "potong", "kepotong", "refund", "topup", "transfer"],
        "rekomendasi": "Perkuat stabilitas gateway pembayaran GoPay dan percepat proses pengembalian saldo otomatis.",
    },
    {
        "kategori": "Performa Aplikasi & Bug",
        "keywords": ["error", "bug", "ngebug", "lemot", "lambat", "keluar", "force", "close", "update", "gps", "maps"],
        "rekomendasi": "Lakukan regresi QA sebelum rilis versi baru, terutama pada stabilitas aplikasi dan akurasi GPS.",
    },
    {
        "kategori": "Tarif, Ongkir & Promo",
        "keywords": ["mahal", "ongkir", "promo", "voucher", "diskon", "harga", "tarif", "biaya"],
        "rekomendasi": "Evaluasi transparansi biaya layanan dan kejelasan syarat penggunaan voucher promo.",
    },
    {
        "kategori": "Akun & Layanan Bantuan",
        "keywords": ["akun", "login", "blokir", "verifikasi", "otp", "cs", "bantuan", "masuk"],
        "rekomendasi": "Sederhanakan alur pemulihan akun/OTP serta percepat respons layanan bantuan pelanggan.",
    },
]


def load_pipeline_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Membaca konfigurasi pipeline dari JSON lalu menimpanya dengan env var jika ada."""
    defaults: dict[str, Any] = {
        "random_seed": 0,
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "ngram_n": 2,
        "num_features": 10000,
        "max_iter": 50,
        "cv_folds": 3,
        "reg_params": [0.01, 0.1, 1.0],
        "hdfs_namenode_host": "namenode",
        "hdfs_namenode_port": 9000,
        "hdfs_raw_path": "hdfs://namenode:9000/data/raw_reviews.parquet",
        "hdfs_clean_path": "hdfs://namenode:9000/data/clean_reviews.parquet",
        "hdfs_output_dir": "hdfs://namenode:9000/output",
    }
    if config_path.is_file():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        defaults.update(loaded)

    defaults["hdfs_namenode_host"] = os.getenv("HDFS_NAMENODE_HOST", defaults["hdfs_namenode_host"])
    defaults["hdfs_namenode_port"] = int(os.getenv("HDFS_NAMENODE_PORT", defaults["hdfs_namenode_port"]))
    defaults["hdfs_raw_path"] = os.getenv("HDFS_RAW_PATH", defaults["hdfs_raw_path"])
    defaults["hdfs_clean_path"] = os.getenv("HDFS_CLEAN_PATH", defaults["hdfs_clean_path"])
    defaults["hdfs_output_dir"] = os.getenv("HDFS_OUTPUT_DIR", defaults["hdfs_output_dir"])
    defaults["random_seed"] = int(os.getenv("RANDOM_SEED", defaults["random_seed"]))
    return defaults


def clean_review_text(text: str | None) -> str:
    """Membersihkan teks (hapus URL, angka panjang, simbol/emoji, case folding, normalisasi)."""
    if not text:
        return ""
    lowered = str(text).lower()
    no_url = re.sub(r"https?://\S+|www\.\S+", " ", lowered)
    no_long_num = re.sub(r"\b\d{4,}\b", " ", no_url)
    alpha_only = re.sub(r"[^a-z\s]", " ", no_long_num)
    tokens = [SLANG_MAP.get(tok, tok) for tok in alpha_only.split()]
    return " ".join(tokens).strip()


def map_score_to_sentiment(score: int | float | None) -> str | None:
    """Memetakan rating bintang (1-5) menjadi kelas sentimen 3 kategori."""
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
    """Menghitung metrik akurasi, presisi, recall, dan F1 dari matriks confusion 3x3."""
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
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    macro_f1 = sum(item["f1"] for item in per_class.values()) / len(CLASS_ORDER)
    return {
        "total": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
