# Arsitektur Pipeline Big Data — Analisis Sentimen Ulasan Gojek

## 1. Diagram Alur End-to-End

```mermaid
flowchart LR
    A["Data Mentah (448.600 ulasan)<br/>reviews_gojek_raw.parquet"] --> B["Ingesti ke Hadoop HDFS<br/>namenode:9000 + datanode"]
    B --> C["Praproses & Anonimisasi PySpark<br/>441.511 ulasan bersih"]
    C --> D["Split 80:20 (seed=0)<br/>Latih: 353.164 | Uji: 88.347"]
    D --> E["Pipeline TF-IDF + Logistic Regression<br/>GridSearch 3-Fold CV (9 kombinasi)"]
    E --> F["Evaluasi & Ekspor<br/>results/tables/ & results/figures/"]
    E --> G["Simpan Model Terbaik ke HDFS<br/>best_sentiment_model"]
    F --> H["Dasbor Interaktif Streamlit<br/>src/dashboard.py"]
    G --> H
```

## 2. Arsitektur 4 Lapisan Sistem
1. **Ingesti & Penyimpanan Terdistribusi (`docker-compose.yml`, `src/ingest.py`)**
   - Cluster Hadoop 3.3.6 (`namenode`, `datanode`, `resourcemanager`, `nodemanager`) menyimpan data dalam format Parquet terkompresi di HDFS (`/bd_data/gojek_dataset/raw/`).
2. **Pemrosesan & Anonimisasi Data (`src/preprocessing.py`)**
   - Menghapus kolom identitas pribadi (`userName`, `userImage`, `reviewId`), membuang baris kosong dan duplikat, menormalkan teks (`[^a-zA-Z\s]`), lalu memetakan rating bintang (`1–2` Negatif, `3` Netral, `4–5` Positif).
   - Pemisahan data latih dan uji (`80:20`, `seed=0`) dilakukan sebelum tahap *fitting* `StringIndexer` dan `IDF` untuk mencegah kebocoran data (*data leakage*).
3. **Pelatihan Model & Penalaan Hyperparameter (`src/modeling.py`)**
   - `Tokenizer` → `StopWordsRemover` (Bahasa Indonesia) → `HashingTF(10000)` → `IDF` → `LogisticRegression(maxIter=10)`.
   - `CrossValidator` 3-Fold menguji 9 kombinasi (`regParam ∈ [0.01, 0.1, 1.0]`, `elasticNetParam ∈ [0.0, 0.5, 1.0]`).
4. **Evaluasi, Visualisasi, & Dasbor (`src/evaluation.py`, `src/visualization.py`, `src/dashboard.py`)**
   - Menghasilkan tabel evaluasi, grafik matplotlib/seaborn/wordcloud, serta dasbor Streamlit dengan pemantauan status HDFS dan inferensi model PySpark langsung dari HDFS.

## 3. Tata Kelola 8 Komponen
1. **Ingesti & HDFS** — akuisisi batch 448.600 baris ke Parquet terdistribusi.
2. **Storage** — replikasi blok HDFS pada container Docker.
3. **Preprocessing** — pembersihan teks NLP dan deduplikasi berbasis PySpark.
4. **Machine Learning** — TF-IDF + Logistic Regression multiclass.
5. **Parallel Execution** — eksekusi DAG PySpark in-memory untuk GridSearch 3-Fold CV.
6. **Ethics & Privacy** — anonimisasi PII sesuai UU PDP No. 27 Tahun 2022 dan pelaporan bias kelas minoritas (`Netral`).
7. **Decision Support** — ekstraksi bobot kata dan pemetaan aspek keluhan operasional.
8. **Data Scale** — pengelolaan skala ratusan ribu ulasan (448.600 mentah → 441.511 bersih → 88.347 uji).
