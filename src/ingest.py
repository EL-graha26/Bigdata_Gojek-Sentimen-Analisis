"""Tahap ingesti data ulasan Gojek dari HDFS atau sampel CSV lokal."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from pyspark.sql import DataFrame, SparkSession

from src.config import SAMPLE_DATA_PATH


def create_spark_session(
    app_name: str = "GojekSentimentAnalysis_Hadoop",
    driver_memory: str | None = None,
) -> SparkSession:
    """Membangun SparkSession yang terkonfigurasi untuk HDFS Docker atau lokal.

    Args:
        app_name: Nama aplikasi Spark.
        driver_memory: Alokasi memori driver Spark (opsional).

    Returns:
        Objek SparkSession aktif.
    """
    memory = driver_memory or os.getenv("SPARK_DRIVER_MEMORY", "4g")
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        .config("spark.driver.memory", memory)
        .getOrCreate()
    )


def load_raw_reviews(
    spark: SparkSession,
    hdfs_raw_path: str,
    use_sample: bool = False,
    sample_path: Path = SAMPLE_DATA_PATH,
) -> Tuple[DataFrame, int]:
    """Membaca dataset mentah dari HDFS Parquet atau sampel CSV lokal.

    Args:
        spark: SparkSession aktif.
        hdfs_raw_path: URI Parquet mentah di HDFS.
        use_sample: Jika True, baca dari berkas sampel CSV lokal.
        sample_path: Lokasi berkas sampel CSV lokal.

    Returns:
        Tuple berisi (DataFrame mentah, jumlah baris mentah).
    """
    if use_sample:
        if not sample_path.is_file():
            raise FileNotFoundError(
                f"Berkas sampel tidak ditemukan: {sample_path}"
            )
        df_raw = (
            spark.read.option("header", "true")
            .option("inferSchema", "true")
            .option("multiLine", "true")
            .option("escape", '"')
            .csv(str(sample_path))
        )
    else:
        df_raw = spark.read.parquet(hdfs_raw_path)

    raw_rows = df_raw.count()
    return df_raw, raw_rows
