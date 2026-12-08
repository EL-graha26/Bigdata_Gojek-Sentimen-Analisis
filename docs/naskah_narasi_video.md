# Naskah Narasi & Panduan Video Penjelasan Proyek (03:30)

Dokumen ini mendampingi video motion graphics **`docs/video_penjelasan_proyek.mp4`** (durasi **3 menit 30 detik**, `1280x720`, 24 fps). Dapat dibacakan saat presentasi atau dijadikan panduan untuk memahami seluruh kode, arsitektur, dan mekanisme proyek.

---

## 00:00 – 00:18 | Bagian 1: Pengenalan Proyek
> Proyek ini adalah sistem **Analisis Sentimen Ulasan Pengguna Gojek** untuk tugas besar Mahadata (`IF25-40402`). Tujuannya mengolah **448.600 ulasan** aplikasi Gojek dari Google Play Store (Oktober 2021 – Oktober 2026) menjadi model klasifikasi sentimen otomatis (**Positif, Netral, Negatif**) serta wawasan perbaikan layanan menggunakan **Apache Hadoop HDFS 3.3.6**, **PySpark 4.2.0 MLlib**, dan dasbor interaktif **Streamlit 1.68.0**.

## 00:18 – 00:40 | Bagian 2: Struktur Repositori & Standar Kode
> Repositori telah ditata sesuai standar akademik:
> - `config/`: berisi konfigurasi cluster (`hadoop.env`), contoh env (`contoh.env`), dan parameter pipeline (`pipeline_config.json`) tanpa kredensial rahasia.
> - `data/`: menyimpan dokumentasi skema (`README.md`) dan `data/sample/reviews_gojek_sample.csv` berisi **300 ulasan teranonimkan**. Berkas mentah 74,5 MB dikecualikan lewat `.gitignore`.
> - `src/`: memecah kode menjadi modul terpisah (`ingest.py`, `preprocessing.py`, `modeling.py`, `evaluation.py`, `pipeline.py`, `visualization.py`, `export_csv.py`, `dashboard.py`).
> - `scripts/`, `tests/`, `notebooks/`, `results/`, dan `docs/` melengkapi reprodusibilitas serta dokumentasi.

## 00:40 – 01:05 | Bagian 3: Infrastruktur Hadoop HDFS & Ingesti (`docker-compose.yml`, `src/ingest.py`)
> Infrastruktur dijalankan via `docker-compose.yml` dengan 4 container **Apache Hadoop 3.3.6**: `namenode` (port `9000` RPC & `9870` Web UI), `datanode` (port `9864`, `9866`), `resourcemanager` (`8088`), dan `nodemanager`.
> Skrip `scripts/prepare_hdfs.sh` mengunggah `reviews_gojek_raw.parquet` ke `/bd_data/gojek_dataset/raw/`. Pada `src/ingest.py`, `create_spark_session()` mengaktifkan `spark.hadoop.dfs.client.use.datanode.hostname=true` agar klien PySpark dapat membaca blok langsung dari `datanode`, serta mendukung mode cepat `--local-sample`.

## 01:05 – 01:30 | Bagian 4: Praproses, Privasi UU PDP, & Split 80:20 (`src/preprocessing.py`)
> Dari **448.600** baris mentah, `preprocess_reviews()` melakukan:
> 1. Menghapus baris dengan `content` atau `score` kosong serta menghapus duplikat berdasarkan pasangan `("content", "at")`.
> 2. Membersihkan teks menjadi huruf kecil dan menghapus angka/tanda baca (`[^a-zA-Z\s]`), menghasilkan **441.511** ulasan bersih.
> 3. **Anonimisasi UU PDP No. 27/2022**: hanya kolom non-identitas (`label` dan `text`) yang dipertahankan; `userName`, `userImage`, dan `reviewId` dibuang.
> 4. Pemetaan skor: bintang `1–2` → `Negatif`, `3` → `Netral`, `4–5` → `Positif`.
> 5. Pemisahan `randomSplit([0.8, 0.2], seed=0)` (**353.164 latih** dan **88.347 uji**) dilakukan **sebelum** pelatihan `StringIndexer` dan `IDF` agar bebas kebocoran data (*data leakage*).

## 01:30 – 01:58 | Bagian 5: Pipeline MLlib & GridSearch CV (`src/modeling.py`)
> Tahapan Spark ML Pipeline dibangun berurutan: `StringIndexer` → `Tokenizer` → `StopWordsRemover` (48 kata umum Bahasa Indonesia) → `HashingTF(10000)` → `IDF` → `LogisticRegression(maxIter=10)`.
> `CrossValidator` 3-Fold menguji 9 kombinasi `regParam ∈ [0.01, 0.1, 1.0]` dan `elasticNetParam ∈ [0.0, 0.5, 1.0]`. Kombinasi terbaik adalah **`regParam = 0.01, elasticNetParam = 0.0` (L2 Ridge)** dengan akurasi rata-rata CV **86,91%**. Model utuh (`PipelineModel`) beserta hasil prediksi disimpan kembali ke HDFS.

## 01:58 – 02:24 | Bagian 6: Evaluasi Model & Analisis Kritis (`src/evaluation.py`, `src/visualization.py`)
> Evaluasi pada **88.347 data uji** menghasilkan akurasi **87,29%**:
> - **Positif** (`61.273` uji): `58.358` benar, Precision `0,91`, Recall `0,95`, F1 `0,93`.
> - **Negatif** (`23.489` uji): `18.601` benar, Precision `0,80`, Recall `0,79`, F1 `0,80`.
> - **Netral** (`3.585` uji): `155` benar, Precision `0,21`, Recall `0,04`, F1 `0,07`.
> Ketimpangan jumlah kelas (Netral hanya 4,1% dari data uji) membuat model cenderung mengarahkan ulasan Netral ke Positif atau Negatif — temuan ini dicatat secara transparan di `results/tables/` dan `README.md`.

## 02:24 – 02:50 | Bagian 7: Fitur & Mekanisme Dasbor Streamlit (`src/dashboard.py`)
> Dasbor Streamlit menggabungkan seluruh visualisasi (Donut Chart, Tren & Tuning CV, Peta Kata Lintas Sentimen, Confusion Matrix interaktif, Sampel Salah Prediksi, dan Halaman Arsitektur 8 Komponen) sekaligus menjaga fitur backend tetap aktif:
> - **Cek Status HDFS**: mengecek koneksi socket ke `localhost:9000` dan menampilkan badge status real-time.
> - **Prediksi Ulasan Live Dual-Mode**: tombol *Prediksi Sentimen* memanggil `ThreadingHTTPServer` lokal di Python untuk menjalankan `PipelineModel` asli dari HDFS (`@st.cache_resource`), dan otomatis fallback ke bobot kata `bobot_fitur_model.csv` + aturan negasi jika HDFS sedang offline.

## 02:50 – 03:15 | Bagian 8: Reprodusibilitas & Unit Test (`scripts/`, `tests/`)
> Untuk menjalankan ulang dari klon baru:
> 1. `python -m pip install -r requirements.txt`
> 2. Uji cepat: `bash scripts/run_pipeline.sh --local-sample` dan `bash scripts/run_eval.sh` (7 unit test pada `tests/test_pipeline.py` selesai dalam `0,003s`).
> 3. Mode penuh HDFS: `bash scripts/prepare_hdfs.sh` lalu `bash scripts/run_pipeline.sh`.
> 4. Jalankan dasbor: `streamlit run src/dashboard.py`.

## 03:15 – 03:30 | Bagian 9: Penutup
> Proyek ini membuktikan alur Big Data yang utuh: dari `448.600` ulasan terdistribusi di HDFS, pelatihan paralel PySpark dengan akurasi `87,29%`, hingga antarmuka Streamlit yang interaktif, patuh privasi UU PDP, dan siap diaudit.
