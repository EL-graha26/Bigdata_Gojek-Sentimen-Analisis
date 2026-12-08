#!/usr/bin/env bash
set -euo pipefail

# Menjalankan pengujian unit dan validasi hasil evaluasi.
# Tambahkan --with-viz untuk sekaligus menghasilkan ulang grafik dari HDFS
# atau --local-sample untuk memvisualisasikan hasil uji sampel.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "[1/2] Menjalankan unit test..."
python -m unittest discover -s tests -v

if [[ "${1:-}" == "--with-viz" ]]; then
  echo "[2/2] Menjalankan visualisasi dari HDFS..."
  python -m src.visualization
elif [[ "${1:-}" == "--local-sample" ]]; then
  echo "[2/2] Menjalankan visualisasi dari sampel lokal..."
  python -m src.visualization --local-sample
else
  echo "[2/2] Melewati regenerasi grafik (gunakan --with-viz atau --local-sample jika perlu)."
fi

echo "Evaluasi selesai."
