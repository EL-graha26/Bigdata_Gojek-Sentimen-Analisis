"""Ekspor hasil prediksi Parquet lokal ke berkas CSV lengkap."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, TABLES_DIR


def export_predictions_to_csv(
    parquet_path: Path = DATA_DIR / "hasil_prediksi.parquet",
    output_file: Path = TABLES_DIR / "hasil_prediksi_lengkap.csv",
) -> int:
    """Membaca hasil prediksi Parquet lokal dan mengekspornya ke CSV.

    Args:
        parquet_path: Lokasi direktori atau berkas Parquet hasil prediksi.
        output_file: Lokasi keluaran CSV lengkap.

    Returns:
        Jumlah baris yang berhasil diekspor.
    """
    df = pd.read_parquet(parquet_path)
    df["sentimen_asli"] = df["label"]
    df["sentimen_prediksi"] = df["pred_label"]

    kolom_teks = next(
        (
            c
            for c in ["ulasan_bersih", "ulasan", "review", "text", "content"]
            if c in df.columns
        ),
        df.columns[0],
    )
    df_export = df[[kolom_teks, "sentimen_asli", "sentimen_prediksi"]]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_export.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"Berhasil mengekspor {len(df_export)} baris ke {output_file}")
    return len(df_export)


if __name__ == "__main__":
    export_predictions_to_csv()
