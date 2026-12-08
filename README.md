# Analisis Sentimen Ulasan Gojek (Mahadata IF25-40402)

Pipeline Big Data terdistribusi untuk klasifikasi sentimen ulasan aplikasi Gojek menggunakan **Apache Hadoop HDFS** (Docker), **PySpark MLlib** (TF-IDF + Logistic Regression dengan 3-Fold Cross-Validation), dan dasbor interaktif **Streamlit**.

## Identitas Kelompok
- **Mata Kuliah**: Mahadata (`IF25-40402`) — Program Studi Teknik Informatika, FTI, Institut Teknologi Sumatera
- **Dosen Pengampu**: Meida Cahyo Untoro, S.Kom., M.Kom.
- **Kelompok**: `[diisi nomor kelompok]`
- **Anggota**:
  - `[Nama Anggota 1]` (`[NIM]`) — `[Akun GitHub/GitLab]`
  - `[Nama Anggota 2]` (`[NIM]`) — `[Akun GitHub/GitLab]`
  - `[Nama Anggota 3]` (`[NIM]`) — `[Akun GitHub/GitLab]`

## Daftar Teknologi & Versi Lingkungan
| Komponen | Versi |
|---|---|
| Sistem Operasi | Windows 10/11 (x64) atau Linux (Ubuntu 22.04+) |
| Docker & Hadoop HDFS/YARN | `apache/hadoop:3.3.6` |
| Python | `3.12.10` |
| PySpark | `4.2.0` |
| Pandas | `3.0.6` |
| Matplotlib / Seaborn / WordCloud | `3.11.2` / `0.13.2` / `1.9.6` |
| Streamlit | `1.68.0` |

## Struktur Repositori
```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docker-compose.yml
├── config/
│   ├── contoh.env
│   ├── hadoop.env
│   └── pipeline_config.json
├── data/
│   ├── README.md
│   └── sample/
│       └── reviews_gojek_sample.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── pipeline.py
│   ├── visualization.py
│   ├── export_csv.py
│   └── dashboard.py
├── notebooks/
│   └── eksplorasi_sentimen_gojek.ipynb
├── scripts/
│   ├── prepare_hdfs.sh
│   ├── run_pipeline.sh
│   └── run_eval.sh
├── tests/
│   └── test_pipeline.py
├── results/
│   ├── figures/
│   └── tables/
└── docs/
    └── arsitektur_pipeline.md
```

## Reprodusibilitas & Cara Menjalankan

### 1. Instalasi Dependensi
Dari folder utama repositori:
```powershell
python -m pip install -r requirements.txt
```

### 2. Mode Uji Cepat (Tanpa Docker/HDFS — Memakai `data/sample/`)
Untuk memverifikasi alur pipeline secara cepat menggunakan 300 sampel teranonimkan (`~15–30 detik`):
```bash
bash scripts/run_pipeline.sh --local-sample
bash scripts/run_eval.sh
```
Atau langsung via Python (Windows/PowerShell):
```powershell
python -m src.pipeline --local-sample
python -m src.visualization --local-sample
python -m unittest discover -s tests -v
```
Keluaran uji sampel tersimpan di `results/sample_run/` agar tidak menimpa hasil evaluasi penuh di `results/tables/`.

### 3. Mode Penuh (Hadoop HDFS di Docker + 448.600 Ulasan)
1. Siapkan `data/reviews_gojek_raw.parquet` (lihat petunjuk pada [data/README.md](data/README.md)), lalu jalankan cluster Hadoop dan unggah ke HDFS (`~1–2 menit`):
   ```bash
   bash scripts/prepare_hdfs.sh
   ```
   *(Atau di PowerShell)*:
   ```powershell
   docker compose up -d
   docker cp data/reviews_gojek_raw.parquet namenode:/tmp/reviews_gojek_raw.parquet
   docker exec namenode hdfs dfs -mkdir -p /bd_data/gojek_dataset/raw
   docker exec namenode hdfs dfs -put -f /tmp/reviews_gojek_raw.parquet /bd_data/gojek_dataset/raw/
   ```
2. Jalankan pipeline ML dan visualisasi penuh (`~3–6 menit` tergantung CPU/RAM):
   ```bash
   bash scripts/run_pipeline.sh
   ```
   *(Atau di PowerShell)*:
   ```powershell
   python -m src.pipeline
   python -m src.visualization
   ```
   Keluaran yang diharapkan:
   - Model `PipelineModel` dan prediksi Parquet di HDFS (`/bd_data/gojek_dataset/processed/`)
   - Tabel evaluasi CSV & `ringkasan_pipeline.json` di `results/tables/`
   - 4 grafik PNG di `results/figures/`

### 4. Menjalankan Dasbor Interaktif Streamlit
```powershell
streamlit run src/dashboard.py
```
Dasbor membaca tabel dari `results/tables/`, mengecek status koneksi HDFS (`localhost:9000`), dan melakukan inferensi sentimen langsung menggunakan `PipelineModel` di HDFS (dengan fallback otomatis ke bobot kata lokal apabila HDFS sedang offline).

## Metodologi, Seed, & Hasil Evaluasi
- **Seed & Pemisahan Data**: `random_seed = 0` (`config/pipeline_config.json`). Data bersih (`441.511` dari `448.600` baris mentah) dipisah menjadi `80%` latih (`353.164`) dan `20%` uji (`88.347`) **sebelum** fitting `StringIndexer` dan `IDF` guna mencegah kebocoran data.
- **Model & Tuning**: `Tokenizer` → `StopWordsRemover` → `HashingTF(10000)` → `IDF` → `LogisticRegression(maxIter=10)` dengan GridSearch 3-Fold CV (9 kombinasi).
- **Hasil Pada Data Uji (`88.347` baris — konsisten dengan `results/tables/`)**:
  - **Parameter Terbaik**: `regParam = 0.01`, `elasticNetParam = 0.0` (Akurasi CV rata-rata: `86,91%`)
  - **Akurasi Data Uji**: `87,29%` (`(58.358 + 155 + 18.601) / 88.347`)
  - **Performa per Kelas (`results/tables/evaluasi_per_kelas.csv`)**:
    - `Positif`: Precision `0,9063`, Recall `0,9524`, F1 `0,9288`
    - `Negatif`: Precision `0,8007`, Recall `0,7919`, F1 `0,7963`
    - `Netral`: Precision `0,2132`, Recall `0,0432`, F1 `0,0719` *(terdampak ketidakseimbangan kelas pada data uji: 3.585 baris Netral)*

## Etika Data, Lisensi, & Atribusi
- **Pelindungan Data Pribadi**: Sesuai UU Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi, kolom identitas pengguna (`userName`, `userImage`, `reviewId`) dihapus pada data sampel dan tidak digunakan dalam pelatihan model.
- **Kredensial**: Tidak ada kata sandi, token, atau rahasia di repositori. Konfigurasi lingkungan mengikuti `config/contoh.env`.
- **Lisensi Kode**: Proyek ini dirilis di bawah lisensi **MIT** ([LICENSE](LICENSE)).
- **Atribusi**: Menggunakan citra container resmi `apache/hadoop:3.3.6` (Apache License 2.0) dan pustaka sumber terbuka Python (`pyspark`, `pandas`, `matplotlib`, `seaborn`, `wordcloud`, `streamlit`).
- **Penggunaan Alat Bantu AI**: Pengembangan sebagian struktur kode, dokumentasi, dan penataan dasbor dibantu oleh asisten pemrograman berbasis AI; seluruh logika pipeline, konfigurasi, serta hasil eksperimen telah diperiksa dan dipahami oleh anggota kelompok.
