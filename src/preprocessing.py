"""Tahap Data Pre-Processing PySpark sesuai alur diagram arsitektur."""

from __future__ import annotations

from typing import Tuple

from pyspark.ml.feature import StopWordsRemover, Tokenizer
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    array_join,
    col,
    length,
    lit,
    lower,
    regexp_replace,
    trim,
    when,
)

from src.config import PII_COLUMNS, SLANG_MAP, STOPWORDS_ID


def preprocess_reviews(df_raw: DataFrame) -> Tuple[DataFrame, int]:
    """Menjalankan 6 langkah Data Pre-Processing sesuai diagram:
    1. Deduplikasi & hapus kolom informasi pribadi (PII)
    2. Imputasi nilai kosong (appVersion dan content)
    3. Regex cleaning (URL, simbol, emoji, angka panjang), case folding, normalisasi teks
    4. Tokenisasi, custom stopwords, & gabung ke kolom `stopwords_string`
    5. Pelabelan 3 kelas (Negatif, Netral, Positif)
    6. Menghapus baris yang memiliki nilai kosong / teks kosong
    """
    # 1. Deduplikasi & hapus kolom informasi pribadi (PII)
    cols_to_drop = [c for c in PII_COLUMNS if c in df_raw.columns]
    df_no_pii = df_raw.drop(*cols_to_drop)
    dedup_keys = ["content", "at"] if "at" in df_no_pii.columns else ["content"]
    df_dedup = df_no_pii.dropDuplicates(dedup_keys)

    # 2. Imputasi nilai kosong untuk `appVersion` dan `content`
    if "appVersion" not in df_dedup.columns:
        df_dedup = df_dedup.withColumn("appVersion", lit("unknown"))
    df_imputed = (
        df_dedup.fillna({"appVersion": "unknown", "content": ""})
        .withColumn(
            "appVersion",
            when(trim(col("appVersion")) == "", lit("unknown")).otherwise(
                trim(col("appVersion"))
            ),
        )
    )

    # 3. Case folding, regex cleaning (URL, angka panjang, simbol/emoji), & normalisasi slang
    cleaned_col = lower(col("content"))
    cleaned_col = regexp_replace(cleaned_col, r"https?://\S+|www\.\S+", " ")
    cleaned_col = regexp_replace(cleaned_col, r"\b\d{4,}\b", " ")
    cleaned_col = regexp_replace(cleaned_col, r"[^a-z\s]", " ")
    cleaned_col = trim(regexp_replace(cleaned_col, r"\s+", " "))

    df_cleaned = df_imputed.withColumn("text", cleaned_col)
    for slang, formal in SLANG_MAP.items():
        # Penggantian batas kata agar tidak merusak substring di dalam kata lain
        df_cleaned = df_cleaned.withColumn(
            "text", regexp_replace(col("text"), rf"\b{slang}\b", formal)
        )
    df_cleaned = df_cleaned.withColumn(
        "text", trim(regexp_replace(col("text"), r"\s+", " "))
    )

    # 4. Tokenisasi, Custom Stopwords, & gabung ke `stopwords_string`
    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    df_tokens = tokenizer.transform(df_cleaned)

    remover = StopWordsRemover(
        inputCol="words", outputCol="filtered_words", stopWords=STOPWORDS_ID
    )
    df_stopped = remover.transform(df_tokens).withColumn(
        "stopwords_string", trim(array_join(col("filtered_words"), " "))
    )

    # 5. Pelabelan 3 kelas berdasarkan rating `score`
    df_labeled = df_stopped.withColumn(
        "label",
        when(col("score").isin(1, 2), "Negatif")
        .when(col("score") == 3, "Netral")
        .when(col("score").isin(4, 5), "Positif"),
    )

    # 6. Menghapus baris yang memiliki nilai kosong atau teks bersih kosong
    df_final = (
        df_labeled.dropna(subset=["label", "text", "stopwords_string", "appVersion"])
        .filter(length(col("stopwords_string")) > 0)
        .select("label", "text", "filtered_words", "stopwords_string", "appVersion", "score")
    )

    clean_rows = df_final.count()
    print(f"[DEBUG][Preprocess] Jumlah baris bersih siap simpan: {clean_rows}")
    return df_final, clean_rows


def save_clean_reviews(df_clean: DataFrame, hdfs_clean_path: str) -> None:
    """Menyimpan data bersih ke HDFS dalam format Parquet."""
    print(f"[DEBUG][Preprocess] Menyimpan data bersih ke: {hdfs_clean_path}")
    df_clean.write.mode("overwrite").parquet(hdfs_clean_path)
