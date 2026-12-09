"""Tahap koneksi SparkSession ke HDFS NameNode/DataNode & pembacaan data mentah."""

from __future__ import annotations

import os
from typing import Tuple

from pyspark.sql import DataFrame, SparkSession


def create_spark_session(
    app_name: str = "GojekSentimentBigData",
    driver_memory: str | None = None,
    hdfs_host: str | None = None,
    hdfs_port: int | None = None,
) -> SparkSession:
    """Membangun SparkSession yang terhubung ke NameNode (:9000) dan DataNode."""
    host = hdfs_host or os.getenv("HDFS_NAMENODE_HOST", "namenode")
    port = hdfs_port or int(os.getenv("HDFS_NAMENODE_PORT", "9000"))
    memory = driver_memory or os.getenv("SPARK_DRIVER_MEMORY", "4g")

    # Debug hint: pantau Spark Web UI pada http://localhost:4040 saat job berjalan.
    # dfs.client.use.datanode.hostname=true wajib aktif agar Spark di Docker terhubung ke DataNode via hostname.
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.hadoop.fs.defaultFS", f"hdfs://{host}:{port}")
        .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        .config("spark.driver.memory", memory)
        .getOrCreate()
    )


def load_raw_reviews(
    spark: SparkSession,
    hdfs_raw_path: str,
) -> Tuple[DataFrame, int]:
    """Membaca dataset mentah Parquet dari HDFS (NameNode & DataNode).

    [SENTUHAN MANUAL] Pastikan file Parquet mentah sudah diunggah ke HDFS di path
    `hdfs://namenode:9000/data/raw_reviews.parquet` sebelum menjalankan pipeline.
    """
    print(f"[DEBUG][Ingest] Membaca blok data mentah dari: {hdfs_raw_path}")
    df_raw = spark.read.parquet(hdfs_raw_path)
    raw_rows = df_raw.count()
    print(f"[DEBUG][Ingest] Kolom terbaca: {df_raw.columns} | Total baris: {raw_rows}")
    return df_raw, raw_rows
