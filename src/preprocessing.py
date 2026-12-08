"""Tahap praproses teks, anonimisasi kolom PII, dan pemisahan data."""

from __future__ import annotations

from typing import Tuple

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lower, regexp_replace, trim, when


def preprocess_reviews(df_raw: DataFrame) -> Tuple[DataFrame, int]:
    """Membersihkan teks ulasan, menghapus duplikat, dan memetakan label sentimen.

    Hanya mempertahankan kolom non-PII ('label' dan 'text') agar mematuhi
    prinsip pelindungan data pribadi.

    Args:
        df_raw: DataFrame ulasan mentah.

    Returns:
        Tuple berisi (DataFrame berlabel siap latih, jumlah baris bersih).
    """
    df_clean = (
        df_raw.dropna(subset=["content", "score"])
        .dropDuplicates(["content", "at"])
        .withColumn(
            "clean_text",
            trim(
                regexp_replace(
                    lower(col("content")), "[^a-zA-Z\\s]", " "
                )
            ),
        )
        .filter(col("clean_text") != "")
    )
    clean_rows = df_clean.count()

    df_labeled = (
        df_clean.withColumn(
            "label",
            when(col("score").isin(1, 2), "Negatif")
            .when(col("score") == 3, "Netral")
            .when(col("score").isin(4, 5), "Positif"),
        )
        .dropna(subset=["label"])
        .select(col("label"), col("clean_text").alias("text"))
    )
    return df_labeled, clean_rows


def split_train_test(
    df_labeled: DataFrame,
    train_ratio: float = 0.8,
    test_ratio: float = 0.2,
    seed: int = 0,
) -> Tuple[DataFrame, DataFrame, int, int]:
    """Memisahkan dataset menjadi data latih dan data uji sebelum fitting fitur.

    Pemisahan dilakukan sebelum tahap TF-IDF dan StringIndexer agar tidak
    terjadi kebocoran data (data leakage) dari data uji ke data latih.

    Args:
        df_labeled: DataFrame bersih dengan kolom 'label' dan 'text'.
        train_ratio: Proporsi data latih.
        test_ratio: Proporsi data uji.
        seed: Seed acak agar pemisahan dapat direproduksi.

    Returns:
        Tuple berisi (train_df, test_df, train_count, test_count).
    """
    train_df, test_df = df_labeled.randomSplit(
        [train_ratio, test_ratio], seed=seed
    )
    train_df.cache()
    test_df.cache()
    return train_df, test_df, train_df.count(), test_df.count()
