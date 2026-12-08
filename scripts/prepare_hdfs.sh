#!/usr/bin/env bash
set -euo pipefail

# Menyiapkan cluster Hadoop Docker dan mengunggah dataset mentah ke HDFS.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

RAW_PARQUET="data/reviews_gojek_raw.parquet"
if [[ ! -f "${RAW_PARQUET}" ]]; then
  echo "Berkas ${RAW_PARQUET} belum tersedia. Lihat data/README.md untuk petunjuk pengadaan data."
  exit 1
fi

docker compose up -d
docker cp "${RAW_PARQUET}" namenode:/tmp/reviews_gojek_raw.parquet
docker exec namenode hdfs dfs -mkdir -p /bd_data/gojek_dataset/raw
docker exec namenode hdfs dfs -put -f /tmp/reviews_gojek_raw.parquet /bd_data/gojek_dataset/raw/
echo "Dataset mentah berhasil diunggah ke HDFS (/bd_data/gojek_dataset/raw/)."
