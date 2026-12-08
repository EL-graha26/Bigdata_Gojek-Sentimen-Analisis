"""Tahap visualisasi hasil evaluasi model sentimen Gojek ke results/figures/."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.sql.functions import col, count, explode, split, when
from wordcloud import WordCloud

from src.config import (
    CLASS_ORDER,
    FIGURES_DIR,
    RESULTS_DIR,
    TABLES_DIR,
    load_pipeline_config,
)
from src.ingest import create_spark_session


def generate_visualizations(use_sample: bool = False) -> None:
    """Membaca prediksi Parquet dan menghasilkan 4 grafik evaluasi ke results/figures/.

    Args:
        use_sample: Jika True, membaca keluaran uji sampel di results/sample_run/.
    """
    config = load_pipeline_config()
    if use_sample:
        base_out = RESULTS_DIR / "sample_run"
        pred_path = str(base_out / "hasil_prediksi.parquet")
        tables_dir = base_out / "tables"
        figures_dir = base_out / "figures"
    else:
        pred_path = f"{config['hdfs_processed_path']}/hasil_prediksi.parquet"
        tables_dir = TABLES_DIR
        figures_dir = FIGURES_DIR

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session(app_name="GojekSentimentVisualization")
    try:
        df_pred = spark.read.parquet(pred_path)
        if "pred_label" not in df_pred.columns:
            df_mapped = df_pred.withColumn(
                "pred_label",
                when(col("prediction") == 0.0, "Positif")
                .when(col("prediction") == 1.0, "Negatif")
                .otherwise("Netral"),
            )
        else:
            df_mapped = df_pred

        warna_kelas = ["#2ecc71", "#f1c40f", "#e74c3c"]

        dist_actual = (
            df_mapped.groupBy("label")
            .count()
            .toPandas()
            .set_index("label")["count"]
        )
        dist_pred = (
            df_mapped.groupBy("pred_label")
            .count()
            .toPandas()
            .set_index("pred_label")["count"]
        )
        df_dist = pd.DataFrame(
            {
                "Sentimen": CLASS_ORDER,
                "Aktual (Data Uji)": [
                    int(dist_actual.get(k, 0)) for k in CLASS_ORDER
                ],
                "Prediksi Model": [
                    int(dist_pred.get(k, 0)) for k in CLASS_ORDER
                ],
            }
        )
        df_dist.to_csv(
            tables_dir / "ringkasan_distribusi_sentimen.csv", index=False
        )

        # 1. Distribusi Sentimen
        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
        x = np.arange(len(CLASS_ORDER))
        width = 0.35
        bars1 = ax.bar(
            x - width / 2,
            df_dist["Aktual (Data Uji)"],
            width,
            label="Label Aktual",
            color=warna_kelas,
            edgecolor="black",
            alpha=0.85,
        )
        bars2 = ax.bar(
            x + width / 2,
            df_dist["Prediksi Model"],
            width,
            label="Prediksi Model (LR)",
            color=warna_kelas,
            edgecolor="black",
            hatch="//",
            alpha=0.65,
        )
        ax.set_title(
            "Perbandingan Distribusi Kelas Sentimen Ulasan Gojek (Data Uji 20%)",
            fontsize=13,
            fontweight="bold",
            pad=15,
        )
        ax.set_ylabel("Jumlah Ulasan", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_ORDER, fontsize=11, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars1:
            ax.annotate(
                f"{int(bar.get_height()):,}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        for bar in bars2:
            ax.annotate(
                f"{int(bar.get_height()):,}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.tight_layout()
        plt.savefig(figures_dir / "1_distribusi_sentimen.png")
        plt.close()

        # 2. Confusion Matrix
        cm_spark = df_mapped.groupBy("label", "pred_label").count().toPandas()
        cm_matrix = pd.DataFrame(0, index=CLASS_ORDER, columns=CLASS_ORDER)
        for _, row in cm_spark.iterrows():
            if (
                row["label"] in CLASS_ORDER
                and row["pred_label"] in CLASS_ORDER
            ):
                cm_matrix.loc[row["label"], row["pred_label"]] = int(
                    row["count"]
                )
        cm_matrix.to_csv(tables_dir / "ringkasan_confusion_matrix.csv")

        plt.figure(figsize=(7.5, 6), dpi=300)
        sns.heatmap(
            cm_matrix,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=True,
            annot_kws={"size": 12, "weight": "bold"},
        )
        plt.title(
            "Confusion Matrix Model Logistic Regression (HDFS + PySpark)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        plt.xlabel("Kelas Prediksi Model", fontsize=11, fontweight="bold")
        plt.ylabel("Kelas Aktual (Ground Truth)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(figures_dir / "2_confusion_matrix.png")
        plt.close()

        # 3. WordCloud Sentimen
        words_df = (
            df_mapped.select(
                "pred_label", explode(split(col("text"), "\\s+")).alias("word")
            )
            .filter("length(word) > 2")
            .groupBy("pred_label", "word")
            .agg(count("*").alias("freq"))
        )
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
        colormaps = {"Positif": "Greens", "Netral": "YlOrBr", "Negatif": "Reds"}
        judul_wc = {
            "Positif": "Sentimen Positif (Dominan Hijau)",
            "Netral": "Sentimen Netral (Dominan Kuning)",
            "Negatif": "Sentimen Negatif (Dominan Merah)",
        }
        for idx, sentimen in enumerate(CLASS_ORDER):
            top_words_pd = (
                words_df.filter(col("pred_label") == sentimen)
                .orderBy(col("freq").desc())
                .limit(120)
                .toPandas()
            )
            freq_dict = dict(zip(top_words_pd["word"], top_words_pd["freq"]))
            if freq_dict:
                wc = WordCloud(
                    width=600,
                    height=450,
                    background_color="white",
                    colormap=colormaps[sentimen],
                    max_words=100,
                    random_state=int(config["random_seed"]),
                ).generate_from_frequencies(freq_dict)
                axes[idx].imshow(wc, interpolation="bilinear")
            else:
                axes[idx].text(
                    0.5, 0.5, "Tidak ada kata", ha="center", va="center"
                )
            axes[idx].set_title(
                judul_wc[sentimen], fontsize=12, fontweight="bold", pad=10
            )
            axes[idx].axis("off")
        plt.suptitle(
            "Kata Kunci Dominan Berdasarkan Hasil Prediksi Model Big Data",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        plt.savefig(
            figures_dir / "3_wordcloud_sentimen.png", bbox_inches="tight"
        )
        plt.close()

        # 4. Evaluasi Per Kelas
        metrik_df = pd.read_csv(tables_dir / "evaluasi_per_kelas.csv").rename(
            columns={"Sentimen": "Kelas"}
        )
        fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
        x = np.arange(len(metrik_df))
        w = 0.25
        b1 = ax.bar(
            x - w, metrik_df["Precision"], w, label="Precision", color="#3498db"
        )
        b2 = ax.bar(
            x, metrik_df["Recall"], w, label="Recall", color="#9b59b6"
        )
        b3 = ax.bar(
            x + w, metrik_df["F1-Score"], w, label="F1-Score", color="#1abc9c"
        )
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Skor (0.0 - 1.0)", fontsize=11)
        ax.set_title(
            "Performa Evaluasi Model per Kelas Sentimen",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metrik_df["Kelas"], fontsize=11, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bars in [b1, b2, b3]:
            for bar in bars:
                ax.annotate(
                    f"{bar.get_height():.2f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
        plt.tight_layout()
        plt.savefig(figures_dir / "4_performa_per_kelas.png")
        plt.close()

        print(f"Visualisasi tersimpan di {figures_dir}")
    finally:
        spark.stop()


def main() -> None:
    """Titik masuk CLI untuk menghasilkan visualisasi evaluasi."""
    parser = argparse.ArgumentParser(
        description="Visualisasi hasil evaluasi model sentimen Gojek"
    )
    parser.add_argument(
        "--local-sample",
        action="store_true",
        help="Gunakan hasil uji sampel di results/sample_run/",
    )
    args = parser.parse_args()
    generate_visualizations(use_sample=args.local_sample)


if __name__ == "__main__":
    main()
