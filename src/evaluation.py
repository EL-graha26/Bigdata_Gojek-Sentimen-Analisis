"""Tahap evaluasi model dan penyimpanan ringkasan hasil ke results/tables/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import HashingTF
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, desc, explode, length, split, when

from src.config import CLASS_ORDER, STOPWORDS_ID, TABLES_DIR


def evaluate_and_export(
    *,
    train_df: DataFrame,
    predictions: DataFrame,
    evaluator: MulticlassClassificationEvaluator,
    best_lr: Any,
    hashing_tf: HashingTF,
    label_labels: List[str],
    grid_rows: List[Dict[str, float]],
    raw_rows: int,
    clean_rows: int,
    train_count: int,
    test_count: int,
    best_reg_param: float,
    best_elastic_net_param: float,
    tables_dir: Path = TABLES_DIR,
) -> TupleDict:
    """Menghitung seluruh metrik evaluasi dan mengekspor tabel hasil ke CSV/JSON.

    Args:
        train_df: DataFrame latih untuk menghitung frekuensi kata fitur.
        predictions: DataFrame hasil prediksi pada data uji.
        evaluator: Evaluator multiclass PySpark.
        best_lr: Model LogisticRegression terbaik hasil GridSearch.
        hashing_tf: Stage HashingTF untuk memetakan indeks kata ke bobot koefisien.
        label_labels: Urutan label kelas dari StringIndexer.
        grid_rows: Hasil akurasi tiap kombinasi parameter GridSearch CV.
        raw_rows: Jumlah baris data mentah.
        clean_rows: Jumlah baris setelah pembersihan.
        train_count: Jumlah baris data latih.
        test_count: Jumlah baris data uji.
        best_reg_param: Nilai regParam terbaik.
        best_elastic_net_param: Nilai elasticNetParam terbaik.
        tables_dir: Direktori penyimpanan berkas tabel hasil.

    Returns:
        Kamus berisi metrik keseluruhan dan DataFrame prediksi dengan nama label.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)

    grid_table = pd.DataFrame(grid_rows).sort_values("accuracy", ascending=False)
    grid_table.insert(0, "rank", range(1, len(grid_table) + 1))
    grid_table.to_csv(tables_dir / "hasil_gridsearch_cv.csv", index=False)

    overall_metrics = {
        "accuracy": evaluator.evaluate(
            predictions, {evaluator.metricName: "accuracy"}
        ),
        "weighted_precision": evaluator.evaluate(
            predictions, {evaluator.metricName: "weightedPrecision"}
        ),
        "weighted_recall": evaluator.evaluate(
            predictions, {evaluator.metricName: "weightedRecall"}
        ),
        "f1_score": evaluator.evaluate(
            predictions, {evaluator.metricName: "f1"}
        ),
    }

    class_metrics = []
    for index, name in enumerate(label_labels):
        label_index = float(index)
        class_metrics.append(
            {
                "Sentimen": name,
                "Precision": evaluator.evaluate(
                    predictions,
                    {
                        evaluator.metricName: "precisionByLabel",
                        evaluator.metricLabel: label_index,
                    },
                ),
                "Recall": evaluator.evaluate(
                    predictions,
                    {
                        evaluator.metricName: "recallByLabel",
                        evaluator.metricLabel: label_index,
                    },
                ),
                "F1-Score": evaluator.evaluate(
                    predictions,
                    {
                        evaluator.metricName: "fMeasureByLabel",
                        evaluator.metricLabel: label_index,
                    },
                ),
            }
        )
    pd.DataFrame(class_metrics).to_csv(
        tables_dir / "evaluasi_per_kelas.csv", index=False
    )

    pred_expr = when(col("prediction") == 0.0, label_labels[0])
    for idx in range(1, len(label_labels)):
        pred_expr = pred_expr.when(col("prediction") == float(idx), label_labels[idx])
    predicted_label = pred_expr.otherwise("Tidak diketahui")

    predictions_named = predictions.withColumn("pred_label", predicted_label)

    actual_counts = (
        predictions_named.groupBy("label")
        .count()
        .toPandas()
        .set_index("label")["count"]
    )
    predicted_counts = (
        predictions_named.groupBy("pred_label")
        .count()
        .toPandas()
        .set_index("pred_label")["count"]
    )
    distribution = pd.DataFrame(
        {
            "Sentimen": CLASS_ORDER,
            "Aktual (Data Uji)": [
                int(actual_counts.get(name, 0)) for name in CLASS_ORDER
            ],
            "Prediksi Model": [
                int(predicted_counts.get(name, 0)) for name in CLASS_ORDER
            ],
        }
    )
    distribution.to_csv(
        tables_dir / "ringkasan_distribusi_sentimen.csv", index=False
    )

    confusion_rows = (
        predictions_named.groupBy("label", "pred_label").count().toPandas()
    )
    confusion_matrix = pd.DataFrame(0, index=CLASS_ORDER, columns=CLASS_ORDER)
    for _, row in confusion_rows.iterrows():
        if row["label"] in CLASS_ORDER and row["pred_label"] in CLASS_ORDER:
            confusion_matrix.loc[row["label"], row["pred_label"]] = int(
                row["count"]
            )
    confusion_matrix.to_csv(tables_dir / "ringkasan_confusion_matrix.csv")

    sample_predictions = (
        predictions_named.select(
            col("label").alias("actual_label"),
            "text",
            "pred_label",
            (col("label") == col("pred_label")).alias("is_correct"),
        )
        .limit(1000)
        .toPandas()
    )
    sample_predictions.to_csv(
        tables_dir / "sampel_prediksi.csv", index=False
    )

    word_counts = (
        train_df.select(explode(split(col("text"), "\\s+")).alias("word"))
        .filter((length(col("word")) > 2) & (~col("word").isin(STOPWORDS_ID)))
        .groupBy("word")
        .count()
        .orderBy(desc("count"))
        .limit(10000)
        .collect()
    )
    coefficient_matrix = best_lr.coefficientMatrix.toArray()
    feature_weights = []
    for class_index, sentiment in enumerate(label_labels):
        weights = [
            {
                "sentiment": sentiment,
                "word": row["word"],
                "coefficient": float(
                    coefficient_matrix[class_index][
                        hashing_tf.indexOf(row["word"])
                    ]
                ),
            }
            for row in word_counts
        ]
        feature_weights.extend(
            sorted(weights, key=lambda item: item["coefficient"], reverse=True)[
                :100
            ]
        )
    pd.DataFrame(feature_weights).to_csv(
        tables_dir / "bobot_fitur_model.csv", index=False
    )

    pipeline_summary = {
        "raw_count": int(raw_rows),
        "clean_count": int(clean_rows),
        "train_count": int(train_count),
        "test_count": int(test_count),
        "accuracy": round(float(overall_metrics["accuracy"]) * 100, 2),
        "f1_score": round(float(overall_metrics["f1_score"]) * 100, 2),
        "best_reg_param": best_reg_param,
        "best_elastic_net_param": best_elastic_net_param,
    }
    (tables_dir / "ringkasan_pipeline.json").write_text(
        json.dumps(pipeline_summary, indent=2), encoding="utf-8"
    )

    return {
        "overall_metrics": overall_metrics,
        "predictions_named": predictions_named,
        "pipeline_summary": pipeline_summary,
    }


TupleDict = Dict[str, Any]
