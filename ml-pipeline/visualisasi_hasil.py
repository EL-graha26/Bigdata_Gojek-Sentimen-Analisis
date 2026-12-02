from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, explode, split, count
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

ROOT_DIR = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT_DIR / "output" / "tables"
FIGURE_DIR = ROOT_DIR / "output" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# 1. inisialisasi spark untuk membaca hasil prediksi dari hdfs
spark = SparkSession.builder \
    .appName("GojekSentimentVisualization") \
    .config("spark.hadoop.dfs.client.use.datanode.hostname", "true") \
    .getOrCreate()

hdfs_pred_path = "hdfs://localhost:9000/bd_data/gojek_dataset/processed/hasil_prediksi.parquet"
df_pred = spark.read.parquet(hdfs_pred_path)

# pemetaan indeks prediksi kembali ke nama kelas
# di spark StringIndexer mengurutkan berdasarkan frekuensi terbanyak: 0=Positif, 1=Negatif, 2=Netral
df_mapped = df_pred.withColumn(
    "pred_label",
    when(col("prediction") == 0.0, "Positif")
    .when(col("prediction") == 1.0, "Negatif")
    .otherwise("Netral")
)

print("menghitung agregasi dari hdfs...")

# 2. agregasi distribusi aktual vs prediksi
dist_actual = df_mapped.groupBy("label").count().toPandas().set_index("label")["count"]
dist_pred = df_mapped.groupBy("pred_label").count().toPandas().set_index("pred_label")["count"]

kelas_urutan = ["Positif", "Netral", "Negatif"]
warna_kelas = ["#2ecc71", "#f1c40f", "#e74c3c"]  # hijau, kuning, merah

df_dist = pd.DataFrame({
    "Sentimen": kelas_urutan,
    "Aktual (Data Uji)": [dist_actual.get(k, 0) for k in kelas_urutan],
    "Prediksi Model": [dist_pred.get(k, 0) for k in kelas_urutan]
})
df_dist.to_csv(TABLE_DIR / "ringkasan_distribusi_sentimen.csv", index=False)

# --- GAMBAR 1: BAR CHART DISTRIBUSI SENTIMEN (HIJAU, KUNING, MERAH) ---
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
x = np.arange(len(kelas_urutan))
width = 0.35

bars1 = ax.bar(x - width/2, df_dist["Aktual (Data Uji)"], width, label="Label Aktual", color=warna_kelas, edgecolor="black", alpha=0.85)
bars2 = ax.bar(x + width/2, df_dist["Prediksi Model"], width, label="Prediksi Model (LR)", color=warna_kelas, edgecolor="black", hatch="//", alpha=0.65)

ax.set_title("Perbandingan Distribusi Kelas Sentimen Ulasan Gojek (Data Uji 20%)", fontsize=13, fontweight="bold", pad=15)
ax.set_ylabel("Jumlah Ulasan", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(kelas_urutan, fontsize=11, fontweight="bold")
ax.legend(frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.4)

for bar in bars1:
    ax.annotate(f"{int(bar.get_height()):,}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar in bars2:
    ax.annotate(f"{int(bar.get_height()):,}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "1_distribusi_sentimen.png")
plt.close()

# --- GAMBAR 2: CONFUSION MATRIX ---
cm_spark = df_mapped.groupBy("label", "pred_label").count().toPandas()
cm_matrix = pd.DataFrame(0, index=kelas_urutan, columns=kelas_urutan)
for _, row in cm_spark.iterrows():
    if row["label"] in kelas_urutan and row["pred_label"] in kelas_urutan:
        cm_matrix.loc[row["label"], row["pred_label"]] = row["count"]

cm_matrix.to_csv(TABLE_DIR / "ringkasan_confusion_matrix.csv")

plt.figure(figsize=(7.5, 6), dpi=300)
sns.heatmap(cm_matrix, annot=True, fmt=",d", cmap="Blues", cbar=True,
            annot_kws={"size": 12, "weight": "bold"})
plt.title("Confusion Matrix Model Logistic Regression (HDFS + PySpark)", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Kelas Prediksi Model", fontsize=11, fontweight="bold")
plt.ylabel("Kelas Aktual (Ground Truth)", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "2_confusion_matrix.png")
plt.close()

# --- GAMBAR 3: WORDCLOUD POSITIF (HIJAU), NETRAL (KUNING), NEGATIF (MERAH) ---
print("mengekstrak kata dominan per sentimen untuk wordcloud...")
words_df = df_mapped.select("pred_label", explode(split(col("text"), "\\s+")).alias("word")) \
    .filter("length(word) > 2") \
    .groupBy("pred_label", "word") \
    .agg(count("*").alias("freq"))

fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
colormaps = {"Positif": "Greens", "Netral": "YlOrBr", "Negatif": "Reds"}
judul_wc = {
    "Positif": "Sentimen Positif (Dominan Hijau)",
    "Netral": "Sentimen Netral (Dominan Kuning)",
    "Negatif": "Sentimen Negatif (Dominan Merah)"
}

for idx, sentimen in enumerate(kelas_urutan):
    top_words_pd = words_df.filter(col("pred_label") == sentimen) \
        .orderBy(col("freq").desc()) \
        .limit(120) \
        .toPandas()
    freq_dict = dict(zip(top_words_pd["word"], top_words_pd["freq"]))

    wc = WordCloud(
        width=600, height=450,
        background_color="white",
        colormap=colormaps[sentimen],
        max_words=100,
        random_state=42
    ).generate_from_frequencies(freq_dict)

    axes[idx].imshow(wc, interpolation="bilinear")
    axes[idx].set_title(judul_wc[sentimen], fontsize=12, fontweight="bold", pad=10)
    axes[idx].axis("off")

plt.suptitle("Kata Kunci Dominan Berdasarkan Hasil Prediksi Model Big Data", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "3_wordcloud_sentimen.png", bbox_inches="tight")
plt.close()

# --- GAMBAR 4: GRAFIK EVALUASI PER-KELAS ---
metrik_df = pd.read_csv(TABLE_DIR / "evaluasi_per_kelas.csv").rename(
    columns={"Sentimen": "Kelas"}
)

fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
x = np.arange(3)
w = 0.25

b1 = ax.bar(x - w, metrik_df["Precision"], w, label="Precision", color="#3498db")
b2 = ax.bar(x, metrik_df["Recall"], w, label="Recall", color="#9b59b6")
b3 = ax.bar(x + w, metrik_df["F1-Score"], w, label="F1-Score", color="#1abc9c")

ax.set_ylim(0, 1.1)
ax.set_ylabel("Skor (0.0 - 1.0)", fontsize=11)
ax.set_title("Performa Evaluasi Model per Kelas Sentimen", fontsize=13, fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels(metrik_df["Kelas"], fontsize=11, fontweight="bold")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

for bars in [b1, b2, b3]:
    for bar in bars:
        ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "4_performa_per_kelas.png")
plt.close()

print("selesai! 4 gambar grafik (.png) dan 2 file tabel (.csv) berhasil dibuat di D:\\hadoop-docker.")