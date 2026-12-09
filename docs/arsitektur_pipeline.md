# Arsitektur Pipeline Big Data — Analisis Sentimen Ulasan Gojek

## 1. Ringkasan 4 Container Docker (`docker-compose.yml`)
1. **`namenode` (`apache/hadoop:3.3.6`)** — Mengelola metadata dan peta blok HDFS (`Port 9870` Web UI, `Port 9000` RPC).
2. **`datanode` (`apache/hadoop:3.3.6`)** — Menyimpan blok fisik data mentah, data bersih, dan tabel output analitik dalam format Parquet.
3. **`pyspark-jupyter` (`python:3.12` + PySpark + JupyterLab)** — Menjalankan seluruh pemrosesan terdistribusi (`Port 8888` JupyterLab, `Port 4040` Spark UI).
4. **`streamlit` (`python:3.12` + PySpark + Streamlit)** — Menarik tabel agregasi dari HDFS ke memori aplikasi dengan `@st.cache_data` dan menampilkan dasbor 2 tab (`Port 8501`).

## 2. Alur Pemrosesan Data & ML (`src/`)
```mermaid
flowchart LR
    A["HDFS Raw Parquet<br/>/data/raw_reviews.parquet"] --> B["Data Pre-Processing (src/preprocessing.py)<br/>Deduplikasi, Hapus PII, Imputasi, Regex,<br/>Stopwords -> stopwords_string, Pelabelan 3 Kelas"]
    B --> C["HDFS Clean Parquet<br/>/data/clean_reviews.parquet"]
    C --> D["Split 80:20 (seed=0) + ClassWeight<br/>(src/modeling.py)"]
    D --> E["NGram(2) + HashingTF(10000) + IDF<br/>Multinomial LR (maxIter=50) + 3-Fold CV"]
    E --> F["Evaluasi & Agregasi Ringkas (src/evaluation.py)<br/>Simpan ke /output/*.parquet"]
    F --> G["Container Streamlit (src/dashboard.py)<br/>@st.cache_data -> Dasbor 2 Tab"]
```

## 3. Daftar Tabel Output Ringkas di HDFS (`/output/`)
- `dashboard_metrics.parquet` — Accuracy, Weighted Precision, Weighted Recall, Weighted F1, dan parameter terbaik 3-Fold CV.
- `distribusi_sentimen.parquet` — Jumlah & persentase sentimen (`Positif`, `Netral`, `Negatif`).
- `tren_versi.parquet` — Tren persentase sentimen per versi rilis (`appVersion`).
- `wordcloud_keluhan.parquet` — Frekuensi kata kunci keluhan dari ulasan `Negatif`.
- `rekomendasi_prioritas.parquet` — Ringkasan kategori keluhan utama dan rekomendasi tindakan.
- `confusion_matrix.parquet` — Matriks confusion 3×3 pada data uji (20%).
- `evaluasi_per_kelas.parquet` — Precision, Recall, dan F1-Score tiap kelas.
