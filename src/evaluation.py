"""Tahap evaluasi model & ekspor tabel ringkas siap visualisasi ke HDFS /output/."""

from __future__ import annotations

from typing import Any, Dict, List

from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    array_contains,
    col,
    count,
    desc,
    explode,
    lit,
    split,
    when,
)

from src.config import CLASS_ORDER, COMPLAINT_CATEGORIES, STOPWORDS_ID


def _build_pred_label_col(label_labels: List[str]):
    """Memetakan indeks prediksi numerik kembali ke label teks."""
    expr = when(col("prediction") == 0.0, label_labels[0])
    for idx in range(1, len(label_labels)):
        expr = expr.when(col("prediction") == float(idx), label_labels[idx])
    return expr.otherwise("Tidak diketahui")


def evaluate_and_save_outputs(
    *,
    spark: SparkSession,
    df_clean: DataFrame,
    predictions: DataFrame,
    evaluator: MulticlassClassificationEvaluator,
    label_labels: List[str],
    raw_count: int,
    clean_count: int,
    train_count: int,
    test_count: int,
    best_reg_param: float,
    best_cv_score: float,
    hdfs_output_dir: str,
) -> Dict[str, Any]:
    """Menghitung metrik evaluasi & tabel agregasi ringkas lalu menyimpannya ke HDFS.

    Seluruh tabel ditulis dalam format Parquet agar Container Streamlit dapat memuatnya
    langsung ke memori secara instan menggunakan @st.cache_data.
    """
    # 1. Metrik evaluasi keseluruhan pada Data Uji (20%)
    overall_metrics = {
        "accuracy": float(evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})),
        "weighted_precision": float(
            evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
        ),
        "weighted_recall": float(
            evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
        ),
        "weighted_f1": float(evaluator.evaluate(predictions, {evaluator.metricName: "f1"})),
    }
    print(f"[DEBUG][Eval] Metrik Uji (20%): {overall_metrics}")

    metrics_df = spark.createDataFrame(
        [
            {
                "accuracy": overall_metrics["accuracy"],
                "weighted_precision": overall_metrics["weighted_precision"],
                "weighted_recall": overall_metrics["weighted_recall"],
                "weighted_f1": overall_metrics["weighted_f1"],
                "best_reg_param": float(best_reg_param),
                "best_cv_score": float(best_cv_score),
                "raw_count": int(raw_count),
                "clean_count": int(clean_count),
                "train_count": int(train_count),
                "test_count": int(test_count),
            }
        ]
    )
    metrics_df.write.mode("overwrite").parquet(f"{hdfs_output_dir}/dashboard_metrics.parquet")

    # 2. Metrik per kelas untuk Grouped Bar Chart (Tab 2)
    per_class_rows = []
    for idx, name in enumerate(label_labels):
        lbl_idx = float(idx)
        per_class_rows.append(
            {
                "sentiment": name,
                "precision": float(
                    evaluator.evaluate(
                        predictions,
                        {evaluator.metricName: "precisionByLabel", evaluator.metricLabel: lbl_idx},
                    )
                ),
                "recall": float(
                    evaluator.evaluate(
                        predictions,
                        {evaluator.metricName: "recallByLabel", evaluator.metricLabel: lbl_idx},
                    )
                ),
                "f1_score": float(
                    evaluator.evaluate(
                        predictions,
                        {evaluator.metricName: "fMeasureByLabel", evaluator.metricLabel: lbl_idx},
                    )
                ),
            }
        )
    spark.createDataFrame(per_class_rows).write.mode("overwrite").parquet(
        f"{hdfs_output_dir}/evaluasi_per_kelas.parquet"
    )

    # 3. Confusion Matrix 3x3 pada Data Uji (Tab 2)
    predictions_named = predictions.withColumn("pred_label", _build_pred_label_col(label_labels))
    cm_counts = predictions_named.groupBy(
        col("label").alias("actual_label"), col("pred_label")
    ).count()
    cm_map = {(r["actual_label"], r["pred_label"]): int(r["count"]) for r in cm_counts.collect()}
    cm_full_rows = [
        {"actual_label": act, "pred_label": pred, "count": cm_map.get((act, pred), 0)}
        for act in CLASS_ORDER
        for pred in CLASS_ORDER
    ]
    spark.createDataFrame(cm_full_rows).write.mode("overwrite").parquet(
        f"{hdfs_output_dir}/confusion_matrix.parquet"
    )

    # 4. Distribusi sentimen keseluruhan data bersih untuk KPI & Donut Chart (Tab 1)
    dist_df = (
        df_clean.groupBy(col("label").alias("sentiment"))
        .agg(count("*").alias("count"))
        .withColumn("percentage", (col("count") / lit(float(clean_count))) * 100.0)
    )
    dist_df.write.mode("overwrite").parquet(f"{hdfs_output_dir}/distribusi_sentimen.parquet")

    # 5. Tren sentimen per versi rilis (appVersion) untuk Line Chart (Tab 1)
    # Ambil maksimal 15 versi dengan jumlah ulasan terbanyak (mengabaikan "unknown")
    top_versions = (
        df_clean.filter(col("appVersion") != "unknown")
        .groupBy("appVersion")
        .agg(count("*").alias("total_version_reviews"))
        .orderBy(desc("total_version_reviews"))
        .limit(15)
    )
    tren_df = (
        df_clean.join(top_versions, on="appVersion", how="inner")
        .groupBy("appVersion", "total_version_reviews", col("label").alias("sentiment"))
        .agg(count("*").alias("count"))
        .withColumn("percentage", (col("count") / col("total_version_reviews")) * 100.0)
    )
    tren_df.write.mode("overwrite").parquet(f"{hdfs_output_dir}/tren_versi.parquet")

    # 6. WordCloud keluhan dari ulasan Negatif (Tab 1)
    neg_df = df_clean.filter(col("label") == "Negatif").cache()
    neg_total = max(neg_df.count(), 1)
    wordcloud_df = (
        neg_df.select(explode(split(col("stopwords_string"), r"\s+")).alias("word"))
        .filter((col("word") != "") & (~col("word").isin(STOPWORDS_ID)))
        .groupBy("word")
        .agg(count("*").alias("count"))
        .orderBy(desc("count"))
        .limit(150)
    )
    wordcloud_df.write.mode("overwrite").parquet(f"{hdfs_output_dir}/wordcloud_keluhan.parquet")

    # 7. Ringkasan rekomendasi prioritas berbasis kategori keluhan di ulasan Negatif (Tab 1)
    priority_rows = []
    for item in COMPLAINT_CATEGORIES:
        cond = None
        for kw in item["keywords"]:
            kw_match = array_contains(col("filtered_words"), kw)
            cond = kw_match if cond is None else (cond | kw_match)
        matched_count = neg_df.filter(cond).count() if cond is not None else 0
        priority_rows.append(
            {
                "kategori": item["kategori"],
                "keluhan_count": int(matched_count),
                "persentase_negatif": round((matched_count / neg_total) * 100.0, 2),
                "rekomendasi": item["rekomendasi"],
            }
        )
    neg_df.unpersist()

    priority_rows.sort(key=lambda x: x["keluhan_count"], reverse=True)
    spark.createDataFrame(priority_rows).write.mode("overwrite").parquet(
        f"{hdfs_output_dir}/rekomendasi_prioritas.parquet"
    )

    print(f"[DEBUG][Eval] Seluruh tabel agregasi berhasil disimpan ke {hdfs_output_dir}/")
    return overall_metrics
