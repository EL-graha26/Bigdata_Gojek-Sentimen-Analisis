# Analisis Sentimen Ulasan Gojek

Pipeline Big Data menggunakan Hadoop HDFS di Docker, PySpark MLlib, FastAPI, dan dashboard React.

## Jalankan Hadoop dan siapkan HDFS

Dari folder utama proyek:

```powershell
docker compose up -d
docker cp data/reviews_gojek_raw.parquet namenode:/tmp/reviews_gojek_raw.parquet
docker exec namenode hdfs dfs -mkdir -p /bd_data/gojek_dataset/raw
docker exec namenode hdfs dfs -put -f /tmp/reviews_gojek_raw.parquet /bd_data/gojek_dataset/raw/
```

## Jalankan pipeline ML

Pasang dependensi Python lalu jalankan perintah dari folder utama:

```powershell
python -m pip install -r backend/requirements.txt
python ml-pipeline/proses_sentimen.py
python ml-pipeline/visualisasi_hasil.py
```

Pipeline melatih model, menyimpan `PipelineModel` dan prediksi ke HDFS, serta membuat tabel evaluasi di `output/tables/` dan grafik di `output/figures/`.

## Jalankan backend

Dari folder utama, buka terminal:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```

Dokumentasi API tersedia di `http://localhost:8000/docs`.

## Jalankan frontend

Buka terminal lain:

```powershell
cd frontend
npm install
npm run dev
```

Buka URL yang ditampilkan Vite. Frontend meneruskan permintaan `/api` ke backend lokal di port 8000.
