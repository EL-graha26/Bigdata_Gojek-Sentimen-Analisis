# Dokumentasi Dataset Ulasan Gojek

## 1. Sumber, Tahun Akses, dan Lisensi
- **Sumber Data**: Ulasan publik aplikasi **Gojek** di Google Play Store (`ulasan-gojek.csv` / `reviews_gojek_raw.parquet`).
- **Rentang Waktu Data**: 7 Oktober 2021 – 28 Oktober 2026 (`448.600` baris mentah).
- **Tahun Akses**: 2026.
- **Lisensi / Izin Penggunaan**: Data dikumpulkan untuk keperluan penelitian akademik dan tugas besar mata kuliah Mahadata (IF25-40402) Program Studi Teknik Informatika, ITERA. Data mentah berukuran besar tidak diunggah ke repositori Git sesuai standar pengumpulan kode.
- **Data Sintetis / Augmentasi**: Tidak ada data sintetis maupun augmentasi. Sampel pada `data/sample/reviews_gojek_sample.csv` merupakan cuplikan acak terstratifikasi (`seed=0`, 100 Positif, 100 Netral, 100 Negatif) dari dataset asli.

## 2. Ukuran dan Lokasi Penyimpanan
- `data/reviews_gojek_raw.parquet`: ~74,5 MB (`448.600` baris, `11` kolom) — dikecualikan via `.gitignore`.
- `data/ulasan-gojek.csv`: ~58,8 MB — dikecualikan via `.gitignore`.
- `data/sample/reviews_gojek_sample.csv`: 300 baris (~45 KB) — **tersedia di repositori** untuk uji cepat pipeline tanpa HDFS.
- Untuk menjalankan pipeline penuh di Hadoop HDFS, unggah `reviews_gojek_raw.parquet` ke `/bd_data/gojek_dataset/raw/` menggunakan `scripts/prepare_hdfs.sh`.

## 3. Skema Kolom

### A. Skema Dataset Mentah (`reviews_gojek_raw.parquet`)
| Kolom | Tipe | Keterangan |
|---|---|---|
| `reviewId` | `string` | Pengenal unik ulasan dari Play Store |
| `userName` | `string` | Nama pengguna (dihapus pada sampel demi privasi) |
| `userImage` | `string` | URL foto profil pengguna (dihapus pada sampel demi privasi) |
| `content` | `string` | Teks ulasan pengguna |
| `score` | `int64` | Rating bintang (`1` sampai `5`) |
| `thumbsUpCount` | `int64` | Jumlah dukungan (*helpful*) pada ulasan |
| `reviewCreatedVersion` | `string` | Versi aplikasi saat ulasan dibuat |
| `at` | `string` | Waktu ulasan (ISO-8601) |
| `replyContent` | `string` | Balasan resmi pengembang (opsional) |
| `repliedAt` | `string` | Waktu balasan resmi (opsional) |
| `appVersion` | `string` | Versi aplikasi tercatat |

### B. Skema Data Sampel Teranonimkan (`data/sample/reviews_gojek_sample.csv`)
| Kolom | Tipe | Keterangan |
|---|---|---|
| `sample_id` | `int` | Nomor urut sampel (`1`–`300`) sebagai pengganti `reviewId` |
| `content` | `string` | Teks ulasan pengguna |
| `score` | `int` | Rating bintang (`1`–`5`) |
| `thumbsUpCount` | `int` | Jumlah dukungan ulasan |
| `at` | `string` | Waktu ulasan |
| `appVersion` | `string` | Versi aplikasi |

## 4. Praproses dan Anonimisasi (UU PDP No. 27 Tahun 2022)
1. **Anonimisasi / Penghapusan PII**: Kolom `userName`, `userImage`, dan `reviewId` tidak disertakan dalam berkas sampel maupun proses pelatihan model. Pemodelan hanya menggunakan kolom `content` dan `score` (serta `at` untuk deduplikasi).
2. **Pembersihan Data**: Menghapus baris dengan `content` atau `score` kosong (`dropna`) dan menghapus duplikat berdasarkan pasangan `("content", "at")`.
3. **Normalisasi Teks**: Mengubah huruf menjadi kecil (*lowercase*), menghapus karakter selain huruf ASCII dan spasi (`[^a-zA-Z\s]`), serta membuang teks yang menjadi kosong setelah dibersihkan (`448.600` mentah → `441.511` bersih).
4. **Pelabelan Sentimen**:
   - `score` `1` atau `2` → `Negatif`
   - `score` `3` → `Netral`
   - `score` `4` atau `5` → `Positif`
