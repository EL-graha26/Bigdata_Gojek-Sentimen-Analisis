"""Dasbor Streamlit 2-Tab untuk memvisualisasikan hasil analitik PySpark dari HDFS."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

# Pastikan root proyek (/app) ada di sys.path saat dijalankan via `streamlit run src/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CLASS_ORDER, load_pipeline_config
from src.ingest import create_spark_session

SENTIMENT_COLORS = {
    "Positif": "#2ecc71",
    "Netral": "#f1c40f",
    "Negatif": "#e74c3c",
}

st.set_page_config(
    page_title="Dasbor Sentimen Ulasan Gojek",
    layout="wide",
)


def _version_sort_key(version: str) -> tuple:
    """Mengurutkan versi rilis aplikasi (misal 4.32.1 -> (4, 32, 1)) secara kronologis."""
    parts = [int(p) for p in re.findall(r"\d+", str(version))]
    return tuple(parts) if parts else (0,)


# Penarikan data dari NameNode (:9000) & DataNode ke memori Streamlit dibungkus @st.cache_data
# agar grafik termuat instan tanpa membaca ulang blok HDFS setiap interaksi UI.
@st.cache_data(ttl=300, show_spinner="Menarik tabel agregasi dari HDFS NameNode & DataNode...")
def load_analytics_from_hdfs(
    hdfs_output_dir: str,
    hdfs_host: str,
    hdfs_port: int,
) -> Dict[str, pd.DataFrame]:
    """Membaca tabel-tabel Parquet ringkas dari HDFS ke Pandas DataFrame di memori."""
    spark = create_spark_session(
        app_name="StreamlitHDFSReader",
        driver_memory=os.getenv("SPARK_DRIVER_MEMORY", "2g"),
        hdfs_host=hdfs_host,
        hdfs_port=hdfs_port,
    )
    table_names = [
        "dashboard_metrics",
        "distribusi_sentimen",
        "tren_versi",
        "wordcloud_keluhan",
        "rekomendasi_prioritas",
        "confusion_matrix",
        "evaluasi_per_kelas",
    ]
    tables: Dict[str, pd.DataFrame] = {}
    try:
        for name in table_names:
            path = f"{hdfs_output_dir}/{name}.parquet"
            tables[name] = spark.read.parquet(path).toPandas()
    finally:
        # Hentikan SparkSession setelah tabel ringkas tersimpan di cache memori Streamlit
        spark.stop()
    return tables


def _render_tab_satisfaction(tables: Dict[str, pd.DataFrame]) -> None:
    """Tab 1: Ringkasan Kepuasan dan Prioritas Perbaikan."""
    dist_df = tables["distribusi_sentimen"].copy()
    tren_df = tables["tren_versi"].copy()
    wc_df = tables["wordcloud_keluhan"].copy()
    rek_df = tables["rekomendasi_prioritas"].copy()

    total_reviews = int(dist_df["count"].sum())
    dist_map = {
        row["sentiment"]: (int(row["count"]), float(row["percentage"]))
        for _, row in dist_df.iterrows()
    }

    # Baris 1: KPI Cards (%) - Total Ulasan, Positif, Negatif, Netral
    col_total, col_pos, col_neg, col_neu = st.columns(4)
    col_total.metric("Total Ulasan Bersih", f"{total_reviews:,}", "100.0%")

    pos_cnt, pos_pct = dist_map.get("Positif", (0, 0.0))
    col_pos.metric("Sentimen Positif", f"{pos_pct:.2f}%", f"{pos_cnt:,} ulasan")

    neg_cnt, neg_pct = dist_map.get("Negatif", (0, 0.0))
    col_neg.metric("Sentimen Negatif", f"{neg_pct:.2f}%", f"{neg_cnt:,} ulasan")

    neu_cnt, neu_pct = dist_map.get("Netral", (0, 0.0))
    col_neu.metric("Sentimen Netral", f"{neu_pct:.2f}%", f"{neu_cnt:,} ulasan")

    st.divider()

    # Baris 2: Kiri = Donut Chart distribusi sentimen | Kanan = Line Chart tren per versi rilis
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Distribusi Sentimen Ulasan")
        dist_ordered = dist_df.set_index("sentiment").reindex(CLASS_ORDER).dropna().reset_index()
        fig_donut = px.pie(
            dist_ordered,
            names="sentiment",
            values="count",
            hole=0.52,
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(margin=dict(t=20, b=20, l=10, r=10), legend_title_text="Sentimen")
        st.plotly_chart(fig_donut, use_container_width=True)

    with right_col:
        st.subheader("Tren Sentimen per Versi Rilis")
        if tren_df.empty:
            st.info("Data versi rilis tidak tersedia.")
        else:
            sorted_versions = sorted(tren_df["appVersion"].unique(), key=_version_sort_key)
            tren_df["appVersion"] = pd.Categorical(
                tren_df["appVersion"], categories=sorted_versions, ordered=True
            )
            tren_df = tren_df.sort_values("appVersion")
            fig_line = px.line(
                tren_df,
                x="appVersion",
                y="percentage",
                color="sentiment",
                markers=True,
                color_discrete_map=SENTIMENT_COLORS,
                labels={
                    "appVersion": "Versi Aplikasi",
                    "percentage": "Persentase (%)",
                    "sentiment": "Sentimen",
                },
            )
            fig_line.update_layout(margin=dict(t=20, b=20, l=10, r=10), yaxis_range=[0, 100])
            st.plotly_chart(fig_line, use_container_width=True)

    st.divider()

    # Baris 3: Kiri = WordCloud keluhan | Kanan = Ringkasan rekomendasi prioritas
    wc_col, rek_col = st.columns(2)

    with wc_col:
        st.subheader("WordCloud Keluhan (Sentimen Negatif)")
        freq_dict = {
            str(row["word"]): int(row["count"])
            for _, row in wc_df.iterrows()
            if str(row["word"]).strip()
        }
        if not freq_dict:
            st.info("Belum ada kata keluhan yang dapat ditampilkan.")
        else:
            wc = WordCloud(
                width=800,
                height=450,
                background_color="white",
                colormap="Reds",
                max_words=100,
                random_state=0,
            ).generate_from_frequencies(freq_dict)
            fig_wc, ax = plt.subplots(figsize=(8, 4.5))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)
            plt.close(fig_wc)

    with rek_col:
        st.subheader("Ringkasan Rekomendasi Prioritas")
        if rek_df.empty:
            st.info("Tabel rekomendasi prioritas belum tersedia.")
        else:
            rek_sorted = rek_df.sort_values("keluhan_count", ascending=False).reset_index(drop=True)
            for idx, row in rek_sorted.iterrows():
                with st.container(border=True):
                    st.markdown(
                        f"**#{idx + 1} {row['kategori']}** "
                        f"(`{int(row['keluhan_count']):,}` ulasan · `{row['persentase_negatif']:.2f}%` dari keluhan)"
                    )
                    st.write(row["rekomendasi"])


def _render_tab_evaluation(tables: Dict[str, pd.DataFrame]) -> None:
    """Tab 2: Evaluasi Performa Model Klasifikasi."""
    metrics_row = tables["dashboard_metrics"].iloc[0]
    cm_df = tables["confusion_matrix"].copy()
    cls_df = tables["evaluasi_per_kelas"].copy()

    # Baris 1: KPI Cards evaluasi model & parameter terbaik 3-Fold CV
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{float(metrics_row['accuracy']) * 100:.2f}%")
    c2.metric("Weighted Precision", f"{float(metrics_row['weighted_precision']) * 100:.2f}%")
    c3.metric("Weighted Recall", f"{float(metrics_row['weighted_recall']) * 100:.2f}%")
    c4.metric("Weighted F1-Score", f"{float(metrics_row['weighted_f1']) * 100:.2f}%")
    c5.metric(
        "Best Params (3-Fold CV)",
        f"regParam = {metrics_row['best_reg_param']}",
        f"CV F1: {float(metrics_row['best_cv_score']) * 100:.2f}%",
    )

    st.caption(
        f"Ringkasan Data Pipeline — Mentah: {int(metrics_row['raw_count']):,} | "
        f"Bersih: {int(metrics_row['clean_count']):,} | "
        f"Train (80%): {int(metrics_row['train_count']):,} | "
        f"Test (20%): {int(metrics_row['test_count']):,}"
    )

    st.divider()

    # Baris 2: Kiri = Heatmap Confusion Matrix | Kanan = Grouped Bar Chart metrik per kelas
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Heatmap Confusion Matrix")
        cm_pivot = (
            cm_df.pivot(index="actual_label", columns="pred_label", values="count")
            .reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
        )
        fig_cm = px.imshow(
            cm_pivot,
            text_auto=",d",
            color_continuous_scale="Blues",
            labels={"x": "Prediksi Model", "y": "Label Aktual", "color": "Jumlah"},
        )
        fig_cm.update_layout(margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with right_col:
        st.subheader("Precision, Recall, dan F1-Score per Kelas")
        cls_ordered = cls_df.set_index("sentiment").reindex(CLASS_ORDER).dropna().reset_index()
        cls_long = cls_ordered.melt(
            id_vars="sentiment",
            value_vars=["precision", "recall", "f1_score"],
            var_name="Metrik",
            value_name="Skor",
        )
        cls_long["Metrik"] = cls_long["Metrik"].replace(
            {"precision": "Precision", "recall": "Recall", "f1_score": "F1-Score"}
        )
        fig_bar = px.bar(
            cls_long,
            x="sentiment",
            y="Skor",
            color="Metrik",
            barmode="group",
            text_auto=".2f",
            labels={"sentiment": "Kelas Sentimen", "Skor": "Skor (0 - 1)"},
        )
        fig_bar.update_layout(margin=dict(t=20, b=20, l=10, r=10), yaxis_range=[0, 1.1])
        st.plotly_chart(fig_bar, use_container_width=True)


def main() -> None:
    """Fungsi utama antarmuka Streamlit."""
    config = load_pipeline_config()
    hdfs_output_dir = config["hdfs_output_dir"]
    hdfs_host = config["hdfs_namenode_host"]
    hdfs_port = int(config["hdfs_namenode_port"])

    header_col, btn_col = st.columns([5, 1])
    with header_col:
        st.title("Dasbor Analisis Sentimen Ulasan Gojek")
        st.caption(f"Sumber analitik: `{hdfs_output_dir}` (HDFS NameNode & DataNode)")
    with btn_col:
        if st.button("Refresh Data HDFS", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    try:
        tables = load_analytics_from_hdfs(hdfs_output_dir, hdfs_host, hdfs_port)
    except Exception as exc:
        # [SENTUHAN MANUAL] Jika error muncul saat pertama kali menjalankan Docker,
        # jalankan pipeline PySpark terlebih dahulu agar tabel /output/*.parquet tersedia di HDFS.
        st.warning("Tabel hasil analitik belum tersedia atau HDFS belum siap.")
        st.info(
            "Pastikan container `namenode` & `datanode` aktif, lalu jalankan pipeline di container `pyspark-jupyter`:\n\n"
            "```bash\n"
            "docker exec -it pyspark-jupyter python -m src.pipeline --stage all\n"
            "```"
        )
        st.caption(f"Detail teknis (untuk debugging manual): `{exc}`")
        return

    tab1, tab2 = st.tabs(
        [
            "Ringkasan Kepuasan dan Prioritas Perbaikan",
            "Evaluasi Performa Model Klasifikasi",
        ]
    )
    with tab1:
        _render_tab_satisfaction(tables)
    with tab2:
        _render_tab_evaluation(tables)


if __name__ == "__main__":
    main()
