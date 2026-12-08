"""Orkestrator utama pipeline analisis sentimen Gojek (HDFS penuh atau sampel lokal)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import RESULTS_DIR, TABLES_DIR, load_pipeline_config
from src.evaluation import evaluate_and_export
from src.ingest import create_spark_session, load_raw_reviews
from src.modeling import train_sentiment_model
from src.preprocessing import preprocess_reviews, split_train_test


def run_pipeline(use_sample: bool = False) -> None:
    """Menjalankan pipeline end-to-end dari ingesti, praproses, pelatihan, hingga evaluasi.

    Args:
        use_sample: Jika True, jalankan uji cepat menggunakan data/sample/ lokal
            tanpa menulis ke HDFS atau menimpa hasil penuh di results/tables/.
    """
    config = load_pipeline_config()
    spark = create_spark_session(
        app_name=(
            "GojekSentimentAnalysis_Sample"
            if use_sample
            else "GojekSentimentAnalysis_Hadoop"
        )
    )

    try:
        df_raw, raw_rows = load_raw_reviews(
            spark,
            hdfs_raw_path=config["hdfs_raw_path"],
            use_sample=use_sample,
        )
        print(f"Baris terbaca: {raw_rows}")

        df_labeled, clean_rows = preprocess_reviews(df_raw)
        print(f"Baris bersih siap diproses: {clean_rows}")

        train_df, test_df, train_count, test_count = split_train_test(
            df_labeled,
            train_ratio=float(config["train_ratio"]),
            test_ratio=float(config["test_ratio"]),
            seed=int(config["random_seed"]),
        )
        print(f"Data latih: {train_count}, Data uji: {test_count}")

        print("Melatih model dengan GridSearch dan 3-Fold Cross-Validation...")
        train_out = train_sentiment_model(train_df, test_df, config)
        print(f"Parameter reg terbaik: {train_out['best_reg_param']}")
        print(
            f"Parameter elastic net terbaik: {train_out['best_elastic_net_param']}"
        )

        target_tables = (
            RESULTS_DIR / "sample_run" / "tables" if use_sample else TABLES_DIR
        )
        eval_out = evaluate_and_export(
            train_df=train_df,
            predictions=train_out["predictions"],
            evaluator=train_out["evaluator"],
            best_lr=train_out["best_lr"],
            hashing_tf=train_out["hashing_tf"],
            label_labels=train_out["label_labels"],
            grid_rows=train_out["grid_rows"],
            raw_rows=raw_rows,
            clean_rows=clean_rows,
            train_count=train_count,
            test_count=test_count,
            best_reg_param=train_out["best_reg_param"],
            best_elastic_net_param=train_out["best_elastic_net_param"],
            tables_dir=target_tables,
        )

        print("Hasil evaluasi:")
        for metric, value in eval_out["overall_metrics"].items():
            print(f"  {metric}: {value:.4f}")

        if use_sample:
            sample_out = RESULTS_DIR / "sample_run"
            model_dir = sample_out / "best_sentiment_model"
            pred_dir = sample_out / "hasil_prediksi.parquet"
            train_out["inference_model"].write().overwrite().save(str(model_dir))
            eval_out["predictions_named"].select(
                "label", "text", "prediction", "pred_label"
            ).write.mode("overwrite").parquet(str(pred_dir))
            print(f"Keluaran uji sampel tersimpan di {sample_out}")
        else:
            hdfs_processed = config["hdfs_processed_path"]
            model_path = f"{hdfs_processed}/best_sentiment_model"
            pred_path = f"{hdfs_processed}/hasil_prediksi.parquet"
            train_out["inference_model"].write().overwrite().save(model_path)
            eval_out["predictions_named"].select(
                "label", "text", "prediction", "pred_label"
            ).write.mode("overwrite").parquet(pred_path)
            print(f"Model dan hasil prediksi tersimpan di {hdfs_processed}")
            print(f"Tabel evaluasi tersimpan di {target_tables}")

        train_df.unpersist()
        test_df.unpersist()
    finally:
        spark.stop()


def main() -> None:
    """Titik masuk CLI untuk menjalankan pipeline sentimen."""
    parser = argparse.ArgumentParser(
        description="Pipeline Big Data Analisis Sentimen Ulasan Gojek"
    )
    parser.add_argument(
        "--local-sample",
        action="store_true",
        help="Jalankan uji cepat pada data/sample/ tanpa menulis ke HDFS",
    )
    args = parser.parse_args()
    run_pipeline(use_sample=args.local_sample)


if __name__ == "__main__":
    main()
