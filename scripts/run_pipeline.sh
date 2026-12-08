#!/usr/bin/env bash
set -euo pipefail

# Menjalankan pipeline pelatihan & evaluasi sentimen Gojek.
# Gunakan flag --local-sample untuk uji cepat memakai data/sample/ tanpa HDFS.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

if [[ "${1:-}" == "--local-sample" ]]; then
  echo "[1/2] Menjalankan pipeline PySpark pada sampel lokal..."
  python -m src.pipeline --local-sample
  echo "[2/2] Membuat visualisasi sampel..."
  python -m src.visualization --local-sample
else
  echo "[1/2] Menjalankan pipeline PySpark pada HDFS..."
  python -m src.pipeline
  echo "[2/2] Membuat visualisasi evaluasi..."
  python -m src.visualization
fi

echo "Pipeline selesai."
