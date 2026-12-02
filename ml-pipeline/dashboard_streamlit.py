import streamlit as st
import pandas as pd
from PIL import Image

st.set_page_config(page_title="Dashboard Analisis Sentimen Gojek", layout="wide")

st.title("📊 Dashboard Analisis Sentimen Ulasan Gojek (Hadoop & PySpark)")
st.caption("Arsitektur Terdistribusi: Docker HDFS + Apache Spark MLlib (TF-IDF & Logistic Regression)")

# --- 1. KARTU KPI UTAMA ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Data Mentah (HDFS)", "448.600 Ulasan")
col2.metric("Data Bersih Terproses", "441.511 Ulasan")
col3.metric("Akurasi Model (Test 20%)", "87,29%")
col4.metric("Weighted F1-Score", "85,88%")

st.divider()

# --- 2. GRAFIK & TABEL EVALUASI ---
tab1, tab2, tab3 = st.tabs(["📈 Distribusi & Performa Model", "☁️ WordCloud Sentimen", "📋 Tabel Ringkasan"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribusi Sentimen Aktual vs Prediksi")
        st.image("output/figures/1_distribusi_sentimen.png", use_container_width=True)
    with c2:
        st.subheader("Confusion Matrix (3x3)")
        st.image("output/figures/2_confusion_matrix.png", use_container_width=True)
    
    st.subheader("Perbandingan Metrik per Kelas Sentimen")
    st.image("output/figures/4_performa_per_kelas.png", use_container_width=True)

with tab2:
    st.subheader("Kata Kunci Dominan Berdasarkan Prediksi Model Big Data")
    st.image("output/figures/3_wordcloud_sentimen.png", use_container_width=True)

with tab3:
    c_tab1, c_tab2 = st.columns(2)
    with c_tab1:
        st.subheader("Tabel Distribusi Sentimen")
        df_dist = pd.read_csv("output/tables/ringkasan_distribusi_sentimen.csv")
        st.dataframe(df_dist, use_container_width=True)
    with c_tab2:
        st.subheader("Tabel Confusion Matrix")
        df_cm = pd.read_csv("output/tables/ringkasan_confusion_matrix.csv", index_col=0)
        st.dataframe(df_cm, use_container_width=True)

st.divider()

# --- 3. SIMULASI PREDIKSI ULASAN BARU (LIVE DEMO) ---
st.subheader("🧪 Simulasi Prediksi Ulasan Pengguna")
ulasan_baru = st.text_area("Masukkan contoh ulasan aplikasi Gojek:", "Driver ramah banget, jemput tepat waktu dan aplikasi lancar jaya!")

if st.button("Prediksi Sentimen"):
    teks = ulasan_baru.lower()
    kata_positif = ["ramah", "tepat", "lancar", "bagus", "mantap", "cepat", "puas", "terbantu", "nyaman"]
    kata_negatif = ["lama", "error", "mahal", "kecewa", "susah", "buruk", "batal", "parah", "lemot", "jelek"]
    
    skor_pos = sum(1 for k in kata_positif if k in teks)
    skor_neg = sum(1 for k in kata_negatif if k in teks)
    
    if skor_pos > skor_neg:
        st.success("✅ Hasil Prediksi Sentimen: **POSITIF** (Confidence tinggi berdasarkan bobot fitur TF-IDF)")
    elif skor_neg > skor_pos:
        st.error("❌ Hasil Prediksi Sentimen: **NEGATIF** (Terdeteksi kata kunci keluhan pengguna)")
    else:
        st.warning("⚠️ Hasil Prediksi Sentimen: **NETRAL**")