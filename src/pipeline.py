"""Orkestrator pipeline Big Data PySpark (Pre-Processing -> HDFS -> MLlib -> HDFS Output)."""

from __future__ import annotations

import argparse

from src.config import load_pipeline_config
from src.evaluation import evaluate_and_save_outputs
from src.ingest import create_spark_session, load_raw_reviews
from src.modeling import compute_class_weights, split_train_test, train_sentiment_model
from src.preprocessing import preprocess_reviews, save_clean_reviews


def run_pipeline(stage: str = "all") -> None:
    """Menjalankan pipeline sesuai diagram arsitektur:
    - stage="preprocess": Baca raw Parquet HDFS -> Preprocessing -> Simpan clean_reviews.parquet
    - stage="train": Baca clean_reviews.parquet -> Split 80:20 -> ClassWeight -> NGram+TF-IDF+LR+CV -> Simpan /output/*.parquet
    - stage="all": Menjalankan kedua tahap secara berurutan.
    """
    config = load_pipeline_config()
    spark = create_spark_session(
        app_name="GojekSentimentPipeline",
        hdfs_host=config["hdfs_namenode_host"],
        hdfs_port=int(config["hdfs_namenode_port"]),
    )

    try:
        raw_count = 0
        if stage in ("all", "preprocess"):
            df_raw, raw_count = load_raw_reviews(spark, config["hdfs_raw_path"])
            df_clean, clean_count = preprocess_reviews(df_raw)
            save_clean_reviews(df_clean, config["hdfs_clean_path"])
            if stage == "preprocess":
                print(f"[INFO] Tahap pre-processing selesai. Data bersih: {clean_count} baris.")
                return

        if stage in ("all", "train"):
            # Selalu baca ulang dari clean_reviews.parquet di HDFS sesuai diagram arsitektur
            print(f"[DEBUG][Pipeline] Memuat data bersih dari HDFS: {config['hdfs_clean_path']}")
            df_clean = spark.read.parquet(config["hdfs_clean_path"]).cache()
            clean_count = df_clean.count()
            if raw_count == 0:
                raw_count = clean_count

            train_df, test_df, train_count, test_count = split_train_test(
                df_clean,
                train_ratio=float(config["train_ratio"]),
                test_ratio=float(config["test_ratio"]),
                seed=int(config["random_seed"]),
            )
            train_weighted, test_weighted = compute_class_weights(train_df, test_df)

            train_out = train_sentiment_model(train_weighted, test_weighted, config)

            evaluate_and_save_outputs(
                spark=spark,
                df_clean=df_clean,
                predictions=train_out["predictions"],
                evaluator=train_out["evaluator"],
                label_labels=train_out["label_labels"],
                raw_count=raw_count,
                clean_count=clean_count,
                train_count=train_count,
                test_count=test_count,
                best_reg_param=train_out["best_reg_param"],
                best_cv_score=train_out["best_cv_score"],
                hdfs_output_dir=config["hdfs_output_dir"],
            )

            # Simpan model terlatih untuk referensi/audit di HDFS
            model_path = f"{config['hdfs_output_dir']}/best_sentiment_model"
            train_out["inference_model"].write().overwrite().save(model_path)
            print(f"[INFO] Pipeline selesai. Output dan model tersimpan di {config['hdfs_output_dir']}")

            df_clean.unpersist()
            train_df.unpersist()
            test_df.unpersist()
    finally:
        spark.stop()


def main() -> None:
    """Titik masuk CLI.

    [SENTUHAN MANUAL] Jalankan di dalam container `pyspark-jupyter`:
      docker exec -it pyspark-jupyter python -m src.pipeline --stage all
    """
    parser = argparse.ArgumentParser(
        description="Pipeline Big Data Analisis Sentimen Gojek (HDFS + PySpark MLlib)"
    )
    parser.add_argument(
        "--stage",
        choices=["all", "preprocess", "train"],
        default="all",
        help="Pilih tahap yang dijalankan (default: all)",
    )
    args = parser.parse_args()
    run_pipeline(stage=args.stage)


if __name__ == "__main__":
    main()
