# Analisis Sentimen Ulasan Gojek (Mahadata IF25-40402)

Pipeline Big Data sederhana berbasis **Docker Compose** dengan **Apache Hadoop HDFS** (`namenode` + `datanode`), **PySpark MLlib & JupyterLab**, dan dasbor interaktif **Streamlit** (`@st.cache_data`).

## Arsitektur 4 Container (`docker-compose.yml`)
| Service | Port | Fungsi |
|---|---|---|
| `namenode` | `9870`, `9000` | Metadata & peta blok HDFS |
| `datanode` | `9864`, `9866` | Penyimpanan blok fisik file Parquet |
| `pyspark-jupyter` | `8888`, `4040` | Pre-processing, `NGram(2)` + TF-IDF + Multinomial LR (`maxIter=50`, `weightCol=classWeight`) + 3-Fold CV |
| `streamlit` | `8501` | Menarik tabel ringkas Parquet dari HDFS ke memori (`@st.cache_data`) & menampilkan dasbor 2 tab |

## Struktur Repositori
```text
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── config/
│   ├── contoh.env
│   ├── hadoop.env
│   └── pipeline_config.json
├── data/
│   ├── README.md
│   └── sample/reviews_gojek_sample.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── pipeline.py
│   └── dashboard.py
├── notebooks/
│   └── eksplorasi_sentimen_gojek.ipynb
├── tests/
│   └── test_pipeline.py
└── docs/
    └── arsitektur_pipeline.md
```

## Langkah Menjalankan (Bagian Sentuhan Manual)

### 1. Jalankan Seluruh Container Docker
```powershell
docker compose up -d --build
```
- NameNode Web UI: `http://localhost:9870`
- JupyterLab: `http://localhost:8888`
- Dasbor Streamlit: `http://localhost:8501`

### 2. Unggah Dataset Mentah ke HDFS *(Sentuhan Manual)*
Letakkan file Parquet hasil scraping di `data/raw_reviews.parquet`, lalu unggah ke HDFS:
```powershell
docker exec namenode hdfs dfs -mkdir -p /data /output
docker exec namenode hdfs dfs -put -f /workspace_data/raw_reviews.parquet /data/raw_reviews.parquet
```

### 3. Jalankan Pipeline PySpark *(Sentuhan Manual)*
Jalankan seluruh tahap (`Pre-Processing` -> `clean_reviews.parquet` -> `Training & Tuning` -> `/output/*.parquet`) dari container `pyspark-jupyter`:
```powershell
docker exec -it pyspark-jupyter python -m src.pipeline --stage all
```
Atau jalankan bertahap untuk debugging manual:
```powershell
docker exec -it pyspark-jupyter python -m src.pipeline --stage preprocess
docker exec -it pyspark-jupyter python -m src.pipeline --stage train
```

### 4. Buka Dasbor Streamlit
Akses `http://localhost:8501`. Klik tombol **Refresh Data HDFS** di pojok kanan atas apabila Anda baru saja menjalankan ulang pipeline PySpark.
- **Tab 1 — Ringkasan Kepuasan dan Prioritas Perbaikan**: KPI Cards (`%`), Donut Chart distribusi sentimen, Line Chart tren sentimen per versi rilis, WordCloud keluhan, dan Ringkasan rekomendasi prioritas.
- **Tab 2 — Evaluasi Performa Model Klasifikasi**: KPI Cards (`Accuracy`, `Weighted Precision`, `Weighted Recall`, `Weighted F1-Score`, parameter terbaik 3-Fold CV), Heatmap Confusion Matrix, dan Grouped Bar Chart Precision/Recall/F1 per kelas.

## Pengujian Unit
```powershell
python -m unittest discover -s tests -v
```
