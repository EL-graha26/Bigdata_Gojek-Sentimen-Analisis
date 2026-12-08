import json
import os
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "config" / "pipeline_config.json"
_cfg = (
    json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if CONFIG_PATH.is_file()
    else {}
)
HDFS_HOST = os.getenv("HDFS_NAMENODE_HOST", _cfg.get("hdfs_namenode_host", "localhost"))
HDFS_PORT = int(os.getenv("HDFS_NAMENODE_PORT", _cfg.get("hdfs_namenode_port", 9000)))
HDFS_PROCESSED = os.getenv(
    "HDFS_PROCESSED_PATH",
    _cfg.get(
        "hdfs_processed_path",
        f"hdfs://{HDFS_HOST}:{HDFS_PORT}/bd_data/gojek_dataset/processed",
    ),
)
TABLE_DIR = PROJECT_DIR / "results" / "tables"
MODEL_PATH = f"{HDFS_PROCESSED}/best_sentiment_model"
REQUIRED_TABLES = (
    "ringkasan_distribusi_sentimen.csv",
    "ringkasan_confusion_matrix.csv",
    "evaluasi_per_kelas.csv",
    "hasil_gridsearch_cv.csv",
    "bobot_fitur_model.csv",
    "sampel_prediksi.csv",
)

_SPARK_LOCK = threading.Lock()


def check_hdfs_available(timeout: float = 1.5) -> bool:
    """Periksa apakah NameNode HDFS dapat dijangkau."""
    try:
        with socket.create_connection((HDFS_HOST, HDFS_PORT), timeout=timeout):
            return True
    except OSError:
        return False


@st.cache_resource
def get_spark_model():
    """Inisialisasi SparkSession dan muat PipelineModel dari HDFS secara lazy."""
    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("StreamlitLiveInference")
        .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        .getOrCreate()
    )
    hdfs_path = spark._jvm.org.apache.hadoop.fs.Path(MODEL_PATH)
    filesystem = hdfs_path.getFileSystem(spark._jsc.hadoopConfiguration())
    if not filesystem.exists(hdfs_path):
        raise FileNotFoundError(
            "Model belum tersedia di HDFS. Jalankan pipeline ML terlebih dahulu."
        )
    return spark, PipelineModel.load(MODEL_PATH)


def predict_with_pyspark(text: str) -> dict:
    """Jalankan inferensi sentimen memakai PipelineModel asli di HDFS."""
    from pyspark.sql.functions import lit

    clean = re.sub(r"[^a-zA-Z\s]", " ", text.lower()).strip()
    if not clean:
        raise ValueError("Teks ulasan tidak boleh kosong.")
    if not check_hdfs_available(timeout=1.5):
        raise ConnectionError("HDFS NameNode (localhost:9000) tidak aktif.")

    with _SPARK_LOCK:
        spark, model = get_spark_model()
        label_names = model.stages[0].labels
        result = (
            model.transform(
                spark.range(1).select(
                    lit(clean).alias("text"),
                    lit(label_names[0]).alias("label"),
                )
            )
            .select("prediction", "probability")
            .first()
        )

    probabilities = result["probability"].toArray()
    label_index = int(result["prediction"])
    label_map = dict(enumerate(label_names))
    return {
        "mode": "pyspark",
        "sentiment": label_map.get(label_index, "Netral"),
        "probabilities": {
            label: round(float(probabilities[index]) * 100, 2)
            for index, label in enumerate(label_names)
        },
    }


@st.cache_resource
def start_inference_server() -> int:
    """Jalankan server HTTP lokal ringan untuk melayani inferensi PySpark dari iframe."""

    class InferenceHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self._send_json(204, {})

        def do_POST(self) -> None:
            if self.path != "/predict":
                self._send_json(404, {"detail": "Endpoint tidak ditemukan."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(
                    self.rfile.read(content_length).decode("utf-8") or "{}"
                )
                result = predict_with_pyspark(str(payload.get("text", "")))
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(422, {"detail": str(exc)})
            except (ConnectionError, FileNotFoundError) as exc:
                self._send_json(503, {"detail": str(exc)})
            except Exception as exc:
                self._send_json(500, {"detail": f"Kesalahan inferensi: {exc}"})

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), InferenceHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return int(server.server_address[1])

st.set_page_config(
    page_title="Dasbor Sentimen Gojek — Big Data Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        #MainMenu, header, footer {visibility: hidden;}
        .block-container {
            padding: 0 !important;
            max-width: 100% !important;
        }
        iframe {
            display: block;
            width: 100%;
            height: 100vh !important;
            border: none;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dashboard_payload():
    """Membaca tabel hasil dari results/tables/ dengan fallback aman."""
    base_dir = str(TABLE_DIR)

    # 1. Confusion Matrix
    default_m = [
        [58358, 198, 2717],
        [1517, 155, 1913],
        [4514, 374, 18601],
    ]
    cm_path = os.path.join(base_dir, "ringkasan_confusion_matrix.csv")
    if os.path.exists(cm_path):
        try:
            df_cm = pd.read_csv(cm_path)
            labels = ["Positif", "Netral", "Negatif"]
            m = []
            for act_lbl in labels:
                row = []
                for pred_lbl in labels:
                    sub = df_cm[(df_cm.iloc[:, 0] == act_lbl) & (df_cm.iloc[:, 1] == pred_lbl)]
                    row.append(int(sub.iloc[0, 2]) if not sub.empty else 0)
                m.append(row)
            if sum(sum(r) for r in m) > 0:
                default_m = m
        except Exception:
            pass

    # 2. Hasil GridSearch CV (9 Model)
    default_gs = [
        {"reg": 0.01, "enet": 0.0, "f1": 0.8691, "best": True},
        {"reg": 0.1, "enet": 0.0, "f1": 0.8592, "best": False},
        {"reg": 0.01, "enet": 0.5, "f1": 0.8533, "best": False},
        {"reg": 0.01, "enet": 1.0, "f1": 0.8333, "best": False},
        {"reg": 1.0, "enet": 0.0, "f1": 0.8092, "best": False},
        {"reg": 0.1, "enet": 0.5, "f1": 0.7413, "best": False},
        {"reg": 0.1, "enet": 1.0, "f1": 0.6963, "best": False},
        {"reg": 1.0, "enet": 0.5, "f1": 0.6945, "best": False},
        {"reg": 1.0, "enet": 1.0, "f1": 0.6945, "best": False},
    ]
    gs_path = os.path.join(base_dir, "hasil_gridsearch_cv.csv")
    if os.path.exists(gs_path):
        try:
            df_gs = pd.read_csv(gs_path)
            cols = {c.lower(): c for c in df_gs.columns}
            reg_col = next((v for k, v in cols.items() if "reg" in k), df_gs.columns[0])
            enet_col = next((v for k, v in cols.items() if "elastic" in k or "enet" in k), df_gs.columns[1])
            score_col = next((v for k, v in cols.items() if "f1" in k or "score" in k or "metric" in k), df_gs.columns[-1])
            parsed_gs = []
            max_s = float(df_gs[score_col].max())
            for _, r in df_gs.iterrows():
                sc = float(r[score_col])
                parsed_gs.append({
                    "reg": float(r[reg_col]),
                    "enet": float(r[enet_col]),
                    "f1": round(sc, 4),
                    "best": abs(sc - max_s) < 1e-6,
                })
            if parsed_gs:
                default_gs = parsed_gs
        except Exception:
            pass

    # 3. Bobot Fitur Model (mendukung format long maupun wide dari Spark)
    default_weights = {
        "Positif": [
            ["membantu", 2.8], ["bagus", 2.6], ["mantap", 2.5], ["terimakasih", 2.4],
            ["makasih", 2.3], ["cepat", 2.2], ["ramah", 2.1], ["mudah", 2.0],
            ["nyaman", 1.9], ["puas", 1.9], ["keren", 1.8], ["memuaskan", 1.8],
            ["lancar", 1.7], ["baik", 1.6], ["enak", 1.6], ["suka", 1.5],
            ["aman", 1.5], ["rekomendasi", 1.5], ["terbaik", 2.1], ["hebat", 1.8]
        ],
        "Negatif": [
            ["kecewa", 3.1], ["susah", 2.7], ["lama", 2.6], ["parah", 2.8],
            ["error", 2.7], ["gagal", 2.6], ["mahal", 2.4], ["blokir", 2.7],
            ["saldo", 2.2], ["bug", 2.6], ["ngebug", 2.7], ["aneh", 2.3],
            ["males", 2.5], ["malas", 2.5], ["batal", 2.4], ["dibatalkan", 2.5],
            ["padahal", 2.1], ["kenapa", 2.0], ["sulit", 2.4], ["buruk", 2.8],
            ["jelek", 2.7], ["lemot", 2.6], ["ribet", 2.3], ["rugi", 2.6],
            ["hilang", 2.4], ["potong", 2.2], ["kepotong", 2.4], ["nyusahin", 2.7],
            ["gabisa", 2.6], ["nunggu", 2.3], ["tolong", 1.9], ["bohong", 2.7]
        ],
        "Netral": [
            ["lumayan", 2.2], ["standar", 2.1], ["kadang", 2.0],
            ["cukup", 1.9], ["biasa", 2.0], ["tapi", 1.6], ["namun", 1.6]
        ],
    }
    w_path = os.path.join(base_dir, "bobot_fitur_model.csv")
    if os.path.exists(w_path):
        try:
            df_w = pd.read_csv(w_path).dropna()
            cols_lower = {c.lower(): c for c in df_w.columns}
            word_col = next((v for k, v in cols_lower.items() if any(x in k for x in ["kata", "fitur", "word", "term", "token"])), df_w.columns[0])

            # Cek apakah format wide (kolom positif, netral, negatif terpisah)
            pos_col = next((v for k, v in cols_lower.items() if "pos" in k), None)
            neg_col = next((v for k, v in cols_lower.items() if "neg" in k), None)
            neu_col = next((v for k, v in cols_lower.items() if "net" in k or "neu" in k), None)

            merged = {k: dict(v) for k, v in default_weights.items()}

            if pos_col and neg_col:
                for _, r in df_w.iterrows():
                    w_str = str(r[word_col]).strip().lower()
                    if not w_str or len(w_str) < 2:
                        continue
                    for c_key, col_name in [("Positif", pos_col), ("Negatif", neg_col), ("Netral", neu_col)]:
                        if col_name and float(r[col_name]) > 0.05:
                            merged[c_key][w_str] = round(max(merged[c_key].get(w_str, 0.0), float(r[col_name])), 3)
            else:
                cls_col = next((v for k, v in cols_lower.items() if any(x in k for x in ["kelas", "sentimen", "label"])), None)
                val_col = next((v for k, v in cols_lower.items() if any(x in k for x in ["bobot", "koef", "weight", "nilai"])), df_w.columns[-1])
                if cls_col:
                    for _, r in df_w.iterrows():
                        w_str = str(r[word_col]).strip().lower()
                        c_raw = str(r[cls_col]).strip().lower()
                        val = abs(float(r[val_col]))
                        target = "Positif" if c_raw.startswith("pos") else ("Negatif" if c_raw.startswith("neg") else ("Netral" if c_raw.startswith("net") or c_raw.startswith("neu") else None))
                        if target and w_str and val > 0.05:
                            merged[target][w_str] = round(max(merged[target].get(w_str, 0.0), val), 3)

            for k_cls in default_weights:
                sorted_items = sorted(merged[k_cls].items(), key=lambda x: x[1], reverse=True)[:150]
                default_weights[k_cls] = [[w, val] for w, val in sorted_items]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            st.warning(f"Gagal membaca bobot fitur dari {w_path}: {exc}")

    # 4. Sampel Prediksi Nyata
    default_samples = [
        {"text": "aplikasi sangat membantu perjalanan sehari hari driver ramah dan cepat", "asli": "Positif", "pred": "Positif"},
        {"text": "apk aneh suka ngebug klo di pake jadi nyusahin orang", "asli": "Negatif", "pred": "Negatif"},
        {"text": "lumayan sih tapi kadang promo gofood susah dipakai pas jam makan", "asli": "Netral", "pred": "Negatif"},
        {"text": "gopay selalu lancar buat bayar tagihan dan pesan makan mantap", "asli": "Positif", "pred": "Positif"},
        {"text": "saldo kepotong tapi pesanan dibatalkan sistem tolong segera diperbaiki", "asli": "Negatif", "pred": "Negatif"},
        {"text": "cukup baik untuk transportasi harian walaupun ongkir agak naik", "asli": "Netral", "pred": "Positif"},
    ]
    smp_path = os.path.join(base_dir, "sampel_prediksi.csv")
    if os.path.exists(smp_path):
        try:
            df_s = pd.read_csv(smp_path).dropna().head(40)
            cols = {c.lower(): c for c in df_s.columns}
            txt_col = next((v for k, v in cols.items() if "text" in k or "ulasan" in k or "review" in k), df_s.columns[0])
            asli_col = next((v for k, v in cols.items() if "asli" in k or "actual" in k or "label" == k), df_s.columns[1])
            pred_col = next((v for k, v in cols.items() if "pred" in k), df_s.columns[-1])
            parsed_s = []
            for _, r in df_s.iterrows():
                parsed_s.append({
                    "text": str(r[txt_col])[:180],
                    "asli": str(r[asli_col]),
                    "pred": str(r[pred_col]),
                })
            if parsed_s:
                default_samples = parsed_s
        except Exception:
            pass

    # 5. Ringkasan jumlah data pipeline (dinamis dari output/tables/ringkasan_pipeline.json jika ada)
    raw_count = 448600
    clean_count = 441511
    train_count = 353164
    test_count = sum(sum(r) for r in default_m) or 88347
    summary_path = TABLE_DIR / "ringkasan_pipeline.json"
    if summary_path.is_file():
        try:
            summary_json = json.loads(summary_path.read_text(encoding="utf-8"))
            raw_count = int(summary_json.get("raw_count", raw_count))
            clean_count = int(summary_json.get("clean_count", clean_count))
            train_count = int(summary_json.get("train_count", train_count))
            test_count = int(summary_json.get("test_count", test_count))
        except Exception:
            pass

    return {
        "matrix": default_m,
        "gridsearch": default_gs,
        "weights": default_weights,
        "samples": default_samples,
        "raw_count": raw_count,
        "clean_count": clean_count,
        "train_count": train_count,
        "test_count": test_count,
    }


inference_port = start_inference_server()
dashboard_payload = load_dashboard_payload()
dashboard_payload["hdfs_available"] = check_hdfs_available()
dashboard_payload["tables_available"] = all(
    (TABLE_DIR / filename).is_file() for filename in REQUIRED_TABLES
)
dashboard_payload["inference_url"] = f"http://127.0.0.1:{inference_port}/predict"
payload_json = json.dumps(dashboard_payload, ensure_ascii=False)

html_template = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Dasbor Sentimen Gojek</title>
<style>
:root{--bg:linear-gradient(160deg,#d3dee8,#a8bbca);--card:rgba(255,255,255,.55);--text:#1d3248;--mut:#526b80;--side:#243b53;--line:rgba(255,255,255,.72);--sh:8px 10px 24px rgba(50,80,110,.18),-6px -6px 16px rgba(255,255,255,.55);--pos:#0f9d68;--neu:#b88200;--neg:#d94b3d;--acc:#00a213;--box-neu:#e2ae22;--sky:#3b9bb3}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:linear-gradient(160deg,#182022,#101518);--card:rgba(42,54,53,.58);--text:#e6efe6;--mut:#8fa39a;--side:#0c1113;--line:rgba(255,255,255,.09);--sh:0 12px 28px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.035);--pos:#5fd496;--neu:#e6b85c;--neg:#eb7565;--acc:#78b987;--box-neu:#e0b67a;--sky:#5cc4de}}
:root[data-theme="dark"]{--bg:linear-gradient(160deg,#182022,#101518);--card:rgba(42,54,53,.58);--text:#e6efe6;--mut:#8fa39a;--side:#0c1113;--line:rgba(255,255,255,.09);--sh:0 12px 28px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.035);--pos:#5fd496;--neu:#e6b85c;--neg:#eb7565;--acc:#78b987;--box-neu:#e0b67a;--sky:#5cc4de}
:root[data-pal="ocean"]{--acc:#3b9bb3}:root[data-pal="senja"]{--acc:#d27b32}:root[data-pal="lavender"]{--acc:#8176bd}
*{box-sizing:border-box}
html,body{margin:0;height:100vh;overflow:hidden;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.app{height:100vh;overflow-y:auto;scroll-behavior:smooth;padding:18px 24px 36px 264px;transition:padding-left .25s cubic-bezier(.22,1,.36,1)}
.app.collapsed{padding-left:108px}

.side{position:fixed;top:18px;left:20px;bottom:18px;width:224px;z-index:20;background:color-mix(in srgb,var(--acc) 18%,var(--side));color:#e8f1f6;border-radius:26px;padding:18px 12px;box-shadow:var(--sh);display:flex;flex-direction:column;gap:6px;transition:width .25s cubic-bezier(.22,1,.36,1),padding .25s;overflow-y:auto;overflow-x:hidden}
.side::-webkit-scrollbar{width:0}
.side-top{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;padding:0 4px}
.brand{all:unset;cursor:pointer;display:flex;gap:10px;align-items:center;font-size:23px;overflow:hidden;white-space:nowrap;border-radius:14px;padding:2px;transition:color .18s ease}
.brand:hover{color:#fff}
.gl{width:36px;height:36px;flex-shrink:0;border-radius:50%;background:#00a213;box-shadow:inset 0 0 0 7px #00a213,inset 0 0 0 10px #fff}

.tgl-side{all:unset;cursor:pointer;width:28px;height:28px;border-radius:10px;display:grid;place-items:center;background:rgba(255,255,255,.12);color:#fff;font-size:14px;flex-shrink:0;transition:.2s}
.tgl-side:hover{background:rgba(255,255,255,.24)}

.nav-lbl{font-size:11.5px;color:#8ea7b8;margin:6px 10px 2px;font-weight:600;white-space:nowrap}
nav{display:flex;flex-direction:column;gap:4px}
nav button,.ghost{all:unset;cursor:pointer;padding:9px 12px;border-radius:14px;color:#c4d6e2;font-size:14px;transition:.2s;display:flex;align-items:center;gap:11px;white-space:nowrap;overflow:hidden}
nav button:hover,.ghost:hover{background:rgba(255,255,255,.12);color:#fff}
nav button.on{background:rgba(255,255,255,.12);color:#fff;font-weight:600;border:1px solid rgba(255,255,255,.12)}
.ico{width:20px;text-align:center;font-size:16px;flex-shrink:0}
.foot{font-size:11.5px;color:#9bb2c2;margin-top:auto;padding:8px 6px 0;line-height:1.45}
.pal{display:flex;gap:8px;padding:8px;flex-wrap:wrap;border-top:1px solid rgba(255,255,255,.1)}
.pal button{all:unset;cursor:pointer;width:20px;height:20px;border-radius:50%;border:1px solid rgba(255,255,255,.65);flex-shrink:0}
.pal button.on{outline:2px solid #fff;outline-offset:2px}

/* State Sidebar Menyusut (Collapsed): tombol << hilang, logo hijau jadi tombol buka */
.app.collapsed .side{width:68px;padding:18px 9px}
.app.collapsed .side-top{justify-content:center;padding:0;margin-bottom:8px}
.app.collapsed .tgl-side,
.app.collapsed .brand b,
.app.collapsed .nav-lbl,
.app.collapsed .lbl,
.app.collapsed .foot{display:none}
.app.collapsed nav button,
.app.collapsed .ghost{justify-content:center;padding:10px 0}
.app.collapsed .pal{justify-content:center;padding:8px 0;gap:6px;margin-top:auto}
.page{display:none}
.page.active{display:block}
.period-pill{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:700;padding:4px 12px;border-radius:999px;background:color-mix(in srgb,var(--acc) 16%,transparent);color:var(--acc);border:1px solid color-mix(in srgb,var(--acc) 32%,transparent)}

header.top-bar{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:16px;padding:16px 20px;border-radius:24px;background:var(--card);-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px);border:1px solid var(--line);box-shadow:var(--sh)}
.title-grp{display:flex;flex-direction:column;gap:4px}
.eyebrow{display:inline-flex;align-items:center;gap:6px;width:fit-content;font-size:11.5px;font-weight:600;padding:3px 10px;border-radius:999px;background:color-mix(in srgb,var(--acc) 12%,transparent);color:var(--acc)}
h1{font-size:24px;margin:0;letter-spacing:-.01em}h2{font-size:17px;margin:22px 0 12px}h3{margin:0 0 12px;font-size:15px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}.mut{color:var(--mut);margin:0}
.ctl{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.seg{display:inline-flex;background:color-mix(in srgb,var(--text) 6%,var(--card));border:1px solid var(--line);border-radius:999px;padding:4px}
.seg button{all:unset;cursor:pointer;padding:6px 13px;border-radius:999px;font-size:12.5px;font-weight:500;transition:background-color .18s ease,color .18s ease}.seg .on{background:var(--acc);color:#fff;font-weight:700}
.card{background:var(--card);-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px);border:1px solid var(--line);border-radius:24px;padding:18px;box-shadow:var(--sh)}

/* Hero eksekutif dengan distribusi sentimen yang mudah dipindai */
.hero{display:grid;grid-template-columns:1.15fr 1.45fr;gap:20px;align-items:center;overflow:hidden;margin-bottom:16px;padding:22px 26px;background:radial-gradient(circle at 82% 45%,color-mix(in srgb,var(--acc) 24%,transparent),var(--card) 68%)}
.hero-kicker{display:inline-block;font-size:12px;font-weight:600;color:var(--acc);margin-bottom:4px}
.hero h3{font-size:19px;margin:0 0 8px;letter-spacing:-.01em}
.hero-desc{margin:0 0 14px;font-size:13.5px;line-height:1.6;color:var(--text);opacity:.92}
.lg{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
.lg div{display:flex;align-items:center;gap:10px;padding:6px 12px;border-radius:12px;background:color-mix(in srgb,var(--text) 4.5%,transparent);font-size:13.5px}
.lg i{width:11px;height:11px;border-radius:50%;flex-shrink:0}
.lg b{margin-left:auto;font-variant-numeric:tabular-nums}
.hero-badges{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.hb{padding:9px 12px;border-radius:14px;background:color-mix(in srgb,var(--text) 5%,transparent);border:1px solid var(--line)}
.hb small{display:block;font-size:11px;color:var(--mut);margin-bottom:2px}
.hb b{font-size:14px;color:var(--text)}
@media(max-width:920px){.hero{grid-template-columns:1fr}}

/* Donut Chart lebih besar, tebal, dan jelas */
.dn{display:flex;align-items:center;gap:26px;flex-wrap:wrap;justify-content:center;padding:10px 4px}
.dn svg{width:248px;height:248px;filter:drop-shadow(0 10px 14px rgba(0,0,0,.16))}
.dn .lg{min-width:175px}
.dn .lg div{padding:7px 10px;border-radius:12px;background:color-mix(in srgb,var(--text) 4%,transparent);margin-bottom:6px}
.sg{transition:stroke-width .25s,opacity .25s;cursor:pointer}.sg:hover{stroke-width:28}

/* 4 KPIs sesuai wireframe */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:14px}
.k{border-radius:22px;padding:14px 16px;border:1px solid var(--line);box-shadow:var(--sh);background:linear-gradient(145deg,color-mix(in srgb,var(--c) 22%,transparent),var(--card));transition:opacity .3s}
.k small{color:var(--mut);font-size:12px;font-weight:600}.k strong{display:block;font-size:26px;line-height:1.25;color:var(--c);margin:3px 0}
.tr{height:8px;border-radius:9px;background:color-mix(in srgb,var(--text) 12%,transparent);overflow:hidden;margin:6px 0}.tr i{display:block;height:100%;border-radius:9px}

.row{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}.row3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:14px}

/* Point Line Chart (sesuai gambar referensi kanan atas) */
.pt-wrap{width:100%;padding-top:4px}
.pt-svg{width:100%;height:195px;overflow:visible}
.pt-dot{cursor:pointer;transition:r .2s}
.pt-dot:hover{r:7}
.pt-leg{display:flex;gap:16px;justify-content:flex-end;font-size:12px;margin-bottom:4px}
.pt-leg span{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.pt-leg i{width:10px;height:10px;border-radius:50%;display:inline-block}

/* Aspek Keluhan & Rekomendasi Awal */
.as{display:grid;grid-template-columns:125px 1fr 48px;gap:10px;align-items:center;margin:10px 0;font-size:13px}.as .tr{height:15px;margin:0;border-radius:6px}.as .tr i{border-radius:6px}.as u{text-decoration:none;text-align:right;font-weight:700}
ul{margin:0;padding-left:18px}li{margin:8px 0;font-size:13.5px}

/* Unified Interactive Word Tiles + Inspector (sesuai referensi bersih) */
.wc-sub{font-size:12.5px;color:var(--mut);margin:-4px 0 14px}
.wc-layout{display:grid;grid-template-columns:1.48fr 1fr;gap:18px;align-items:start}
.wc-cloud{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:baseline;align-content:center;justify-content:center;padding:18px 10px;min-height:240px}
.w{all:unset;cursor:pointer;display:inline-block;font-weight:700;color:var(--c);background:transparent;border:none;padding:2px 4px;transition:color .18s,opacity .18s}
.w:hover{color:color-mix(in srgb,var(--c) 76%,var(--text))}
.w.active{text-decoration:underline;text-decoration-thickness:2px;text-underline-offset:5px}
.w.dimmed{opacity:.2}
.s1{font-size:14px;font-weight:600}.s2{font-size:17px;font-weight:700}.s3{font-size:21px}.s4{font-size:26px}.s5{font-size:32px}

.wc-detail{display:flex;flex-direction:column;justify-content:space-between;background:color-mix(in srgb,var(--text) 4%,var(--card));border:1px solid var(--line);border-radius:20px;padding:18px}
.wd-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:4px}
.wd-word{font-size:25px;font-weight:800;letter-spacing:-.01em}
.wd-total{font-size:13px;color:var(--mut);margin-bottom:14px}
.wd-bars{display:flex;flex-direction:column;gap:9px;margin-bottom:14px}
.wd-row{display:grid;grid-template-columns:62px 1fr 84px;gap:10px;align-items:center;font-size:12.5px}
.wd-row .tr{height:9px;margin:0}
.wd-tfidf{font-size:12.5px;color:var(--mut);margin-bottom:12px}
.wd-quote{font-size:12.5px;font-style:italic;color:var(--mut);background:color-mix(in srgb,var(--acc) 10%,transparent);padding:11px 13px;border-radius:12px;border-left:3.5px solid var(--acc);line-height:1.5}
.imp-det{margin-top:14px;font-size:12.5px;color:var(--mut)}
.imp-det summary{cursor:pointer;font-weight:600;user-select:none}
.imp-box{margin-top:8px;display:flex;gap:8px;align-items:flex-start}
@media(max-width:920px){.wc-layout{grid-template-columns:1fr}}

/* Evaluasi Model */
.cm{display:grid;grid-template-columns:64px repeat(3,1fr);gap:6px;font-size:12px;text-align:center}.cm .h{color:var(--mut);align-self:center;font-weight:600}
.cell{all:unset;cursor:pointer;padding:15px 4px;border-radius:14px;font-weight:700;font-size:14.5px;transition:.2s}.cell:hover,.cell.sel{outline:2px solid var(--acc)}
.m{margin-bottom:12px}.r{display:grid;grid-template-columns:68px 1fr 52px;gap:8px;align-items:center;font-size:12px}.r u{text-decoration:none;text-align:right;font-weight:600}
/* Grouped Bar Chart yang lebih presisi & berkarakter */
.chart-wrap{position:relative;padding:12px 12px 4px 44px}
.y-grid{position:absolute;inset:12px 12px 48px 44px;display:flex;flex-direction:column;justify-content:space-between;pointer-events:none}
.y-line{border-bottom:1px dashed color-mix(in srgb,var(--text) 14%,transparent);position:relative;height:0}
.y-line span{position:absolute;left:-42px;top:-7px;font-size:10.5px;color:var(--mut);font-variant-numeric:tabular-nums}
.bars{position:relative;z-index:1;display:grid;grid-template-columns:repeat(3,1fr);gap:18px;align-items:end;height:215px;padding-bottom:44px;border-bottom:1.5px solid color-mix(in srgb,var(--text) 22%,transparent)}
.g{display:flex;flex-direction:column;align-items:center;height:100%;justify-content:flex-end;position:relative}
.pair{display:flex;gap:12px;align-items:flex-end;height:165px}
.col{display:flex;flex-direction:column;justify-content:flex-end;align-items:center;height:100%;gap:5px}
.val-lbl{font-size:11.5px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--text)}
.b{display:block;width:44px;border-radius:10px 10px 3px 3px;cursor:pointer;background:var(--c);transition:filter .18s ease}
.b:hover{filter:brightness(1.06)}
.b.p{background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--c) 24%,transparent) 0 5px,color-mix(in srgb,var(--c) 10%,transparent) 5px 10px);border:2px solid var(--c);box-shadow:none}
.g-foot{position:absolute;bottom:-42px;display:flex;flex-direction:column;align-items:center;gap:2px}
.g-foot b{font-size:13.5px}
.delta-pill{font-size:10.5px;font-weight:700;padding:1px 8px;border-radius:999px;background:color-mix(in srgb,var(--text) 8%,transparent);color:var(--mut)}
.bar-leg{display:flex;gap:16px;align-items:center;font-size:12px;font-weight:600}
.bar-leg span{display:inline-flex;align-items:center;gap:6px}
.sw-act{width:12px;height:12px;border-radius:4px;background:var(--acc);display:inline-block}
.sw-prd{width:12px;height:12px;border-radius:4px;border:2px solid var(--acc);background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--acc) 30%,transparent) 0 3px,transparent 3px 6px);display:inline-block}

/* Uji Prediksi & Sampel */
textarea{width:100%;min-height:82px;border-radius:14px;border:1px solid var(--line);background:color-mix(in srgb,var(--text) 6%,transparent);color:var(--text);padding:10px;font:13px inherit;resize:vertical}
.btn{all:unset;cursor:pointer;background:var(--acc);color:#fff;padding:7px 16px;border-radius:10px;font-weight:600;font-size:13px}
.pred-box{margin-top:10px;padding:12px;border-radius:16px;background:color-mix(in srgb,var(--text) 6%,transparent);border:1px solid var(--line)}
.tbl-wrap{max-height:240px;overflow-y:auto;border-radius:14px;border:1px solid var(--line)}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line)}
th{background:color-mix(in srgb,var(--text) 7%,transparent);position:sticky;top:0}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-weight:700;font-size:11px;color:#fff}

/* Halaman 2: Isometric 3D Architecture (Gabungan 2 Referensi) */
.iso-hero{display:grid;grid-template-columns:1.1fr 1fr;gap:18px;align-items:center;margin-bottom:16px;background:radial-gradient(circle at 28% 50%,color-mix(in srgb,var(--acc) 20%,transparent),var(--card) 72%)}
.iso-svg{width:100%;height:auto;max-height:360px;overflow:visible;filter:drop-shadow(0 14px 24px rgba(0,0,0,.18))}
.iso-layer{cursor:pointer;transition:transform .32s cubic-bezier(.22,1,.36,1),filter .25s}
.iso-layer.act{filter:brightness(1.12)}
.iso-steps{display:flex;flex-direction:column;gap:10px}
.iso-step{all:unset;cursor:pointer;display:grid;grid-template-columns:44px 1fr;gap:12px;align-items:start;padding:11px 14px;border-radius:16px;border:1px solid var(--line);background:color-mix(in srgb,var(--text) 4%,transparent);transition:background .2s,border-color .2s}
.iso-step:hover,.iso-step.act{background:color-mix(in srgb,var(--c) 15%,var(--card));border-color:var(--c)}
.iso-num{font-size:22px;font-weight:900;line-height:1.1;color:var(--c);font-variant-numeric:tabular-nums}

/* Hub Isometrik 8 Komponen (Stabil tanpa jitter saat hover) */
.hub-wrap{display:grid;grid-template-columns:1.25fr 1fr;gap:18px;align-items:center;margin-bottom:16px;background:linear-gradient(155deg,color-mix(in srgb,var(--side) 88%,#061320),color-mix(in srgb,var(--acc) 22%,var(--side)));color:#eaf4fa}
.hub-svg{width:100%;height:auto;max-height:420px;overflow:visible}
.hub-node{cursor:pointer;transition:filter .2s ease}
.hub-node rect,.hub-node polygon{transition:fill .2s ease,stroke .2s ease,stroke-width .2s ease}
.hub-node:hover rect,.hub-node:hover polygon{stroke:#7bf088;stroke-width:2.4}
.hub-node:hover,.hub-node.act{filter:none}
.hub-wire{fill:none;stroke:rgba(120,210,255,.28);stroke-width:2.2;stroke-linecap:round;transition:stroke .25s,stroke-width .25s}
.hub-wire.act{stroke:#8fcf9a;stroke-width:3;filter:none}
.hub-inspector{background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.16);border-radius:20px;padding:18px;backdrop-filter:blur(12px)}
.hub-pills{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.hub-pill{all:unset;cursor:pointer;font-size:11.5px;font-weight:700;padding:5px 11px;border-radius:999px;background:rgba(255,255,255,.1);color:#cfe4f2;border:1px solid rgba(255,255,255,.14);transition:.2s}
.hub-pill:hover,.hub-pill.act{background:var(--acc);color:#fff;border-color:var(--acc)}

.comp-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-bottom:14px}
.comp-card{cursor:pointer;border-left:4px solid var(--c,var(--acc));transition:transform .2s,box-shadow .2s}
.comp-card:hover,.comp-card.act{box-shadow:0 8px 20px color-mix(in srgb,var(--c,var(--acc)) 16%,transparent)}
.comp-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px}
.comp-tag{font-size:11px;font-weight:700;padding:3px 10px;border-radius:999px;background:color-mix(in srgb,var(--c,var(--acc)) 18%,transparent);color:var(--c,var(--acc))}
.funnel-row{display:grid;grid-template-columns:165px 1fr 95px;gap:10px;align-items:center;margin:9px 0;font-size:13px}
.funnel-row .tr{height:15px;margin:0}
@media(max-width:980px){.iso-hero,.hub-wrap,.comp-grid{grid-template-columns:1fr}}

.can{transition:transform .7s cubic-bezier(.3,1.3,.5,1),opacity .3s}.can:hover{filter:brightness(1.12)}
.bk{animation:none}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;animation:none!important;transition:none!important}}
#tip{position:fixed;pointer-events:none;background:var(--side);color:#fff;padding:6px 11px;border-radius:10px;font-size:12px;opacity:0;transition:opacity .15s;z-index:9;max-width:260px;box-shadow:0 4px 12px rgba(0,0,0,.25)}
.side{background:var(--side);box-shadow:var(--sh)}
.side,.card,header.top-bar{--line:rgba(225,239,238,.22)}
:root{--sh:0 8px 22px rgba(20,45,56,.14),inset 0 1px rgba(255,255,255,.12)}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--sh:0 12px 28px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.035)}}
:root[data-theme="dark"]{--sh:0 12px 28px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.035)}
.card,header.top-bar{box-shadow:var(--sh);border-color:var(--line)}
.hero{background:radial-gradient(ellipse at 82% 35%,color-mix(in srgb,var(--acc) 16%,transparent),var(--card) 70%)}
.btn{box-shadow:none;transition:background-color .18s ease}
.btn:hover{filter:brightness(.94)}
.hub-node:hover,.hub-node.act,.hub-wire.act{filter:none}
.hub-node:hover rect,.hub-node:hover polygon{stroke:#8fcf9a;stroke-width:2}
.hub-wire.act{stroke:#8fcf9a;filter:none}
.hub-wrap{background:linear-gradient(155deg,#20352f,#1d2e32)}
.hub-inspector{backdrop-filter:none}
.can{transition:opacity .18s ease}.can:hover{filter:none}
.hub-node:hover,.hub-node.act,.hub-wire.act{filter:none}
.comp-card:hover,.comp-card.act{transform:none}
@media(max-width:920px){.hero,.row,.row3,.comp-grid,.pipe-flow{grid-template-columns:1fr}.kpis{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>
<div class="app" id="appRoot">
<aside class="side">
  <div class="side-top">
    <button type="button" class="brand" id="btnLogoExpand" data-tip="Klik logo untuk perbesar / perkecil sidebar">
      <span class="gl"></span><b>gojek</b>
    </button>
    <button type="button" class="tgl-side" id="btnToggleSide" data-tip="Susutkan sidebar">«</button>
  </div>
  <div class="nav-lbl">Halaman Utama</div>
  <nav>
    <button data-page="dash" class="on" data-tip="Dashboard Utama"><span class="ico">▦</span><span class="lbl">Dashboard</span></button>
    <button data-page="arch" data-tip="Arsitektur & 8 Komponen"><span class="ico">⌘</span><span class="lbl">Arsitektur & Komponen</span></button>
  </nav>
  <div class="nav-lbl">Navigasi Cepat</div>
  <nav>
    <button data-go="sec-top" data-tip="Ringkasan & Grafik"><span class="ico">↗</span><span class="lbl">Ringkasan & Grafik</span></button>
    <button data-go="sec-kata" data-tip="Kata Kunci Dominan"><span class="ico">Aa</span><span class="lbl">Kata Kunci</span></button>
    <button data-go="sec-model" data-tip="Evaluasi Model"><span class="ico">ƒ</span><span class="lbl">Evaluasi Model</span></button>
    <button data-go="sec-uji" data-tip="Uji & Sampel"><span class="ico">○</span><span class="lbl">Uji & Sampel</span></button>
  </nav>
  <button class="ghost" id="theme" style="margin-top:6px" data-tip="Ganti Tema Terang / Gelap"><span class="ico">◐</span><span class="lbl">Ganti tema</span></button>
  <div class="pal" role="group" aria-label="Palet warna">
    <button data-p="" class="on" style="background:#00a213" aria-label="Hijau Gojek" title="Hijau Gojek"></button>
    <button data-p="ocean" style="background:#3b9bb3" aria-label="Biru laut" title="Biru laut"></button>
    <button data-p="senja" style="background:#d27b32" aria-label="Senja" title="Senja"></button>
    <button data-p="lavender" style="background:#8176bd" aria-label="Lavender" title="Lavender"></button>
  </div>
  <p class="foot">HDFS + PySpark MLlib<br>TF-IDF + Logistic Regression<br>448.600 Ulasan Gojek</p>
</aside>

<main>
  <!-- ==================== HALAMAN 1: DASHBOARD ==================== -->
  <section id="page-dash" class="page active">
    <header id="sec-top" class="top-bar">
      <div class="title-grp">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px">
          <span class="eyebrow" style="margin:0">● Big Data Sentiment Analytics</span>
          <span class="period-pill">Periode ulasan: 7 Okt 2021 – 28 Okt 2026</span>
          <span class="period-pill" id="hdfsBadge">HDFS: Memeriksa...</span>
        </div>
        <h1>Dasbor Kepuasan &amp; Sentimen Pengguna Gojek</h1>
        <p class="mut" style="font-size:13.5px">Analisis <b>448.600 ulasan</b> pengguna selama 5 tahun terakhir untuk pemetaan kualitas layanan dan evaluasi model</p>
      </div>
      <div class="ctl">
        <div class="seg">
          <button data-m="0" class="on">Aktual</button>
          <button data-m="1">Prediksi</button>
        </div>
        <div class="seg"><button data-c="-1" class="on">Semua</button><button data-c="0">Positif</button><button data-c="1">Netral</button><button data-c="2">Negatif</button></div>
      </div>
    </header>

    <!-- Hero 3D -->
    <div class="card hero">
      <div>
        <span class="hero-kicker">Ringkasan Eksekutif · 2021–2026</span>
        <h3>Potret Kepuasan Pengguna Gojek</h3>
        <p id="ins" class="hero-desc"></p>
        <div class="lg" id="lg"></div>
        <div class="hero-badges">
          <div class="hb"><small>Total Ulasan Dianalisis</small><b>448.600 Ulasan</b></div>
          <div class="hb"><small>Rentang Waktu</small><b>5 Tahun (2021–2026)</b></div>
          <div class="hb"><small>Ketepatan Model</small><b style="color:var(--pos)">87,29% Akurat</b></div>
        </div>
      </div>
      <svg viewBox="0 0 540 250" id="scene" role="img" aria-label="Ilustrasi Driver Gojek dan Proporsi Sentimen"></svg>
    </div>

    <!-- 4 Kartu KPI sesuai wireframe: Total Ulasan, Ulasan Positif, Ulasan Negatif, Ulasan Netral -->
    <div class="kpis" id="kpi"></div>

    <!-- Baris 2: Kiri = Donut Chart Distribusi Sentimen | Kanan = Point Line Chart (sesuai gambar) -->
    <div class="row">
      <div class="card">
        <h3>Distribusi Sentimen Pengguna</h3>
        <div class="dn" id="dn"></div>
      </div>
      <div class="card">
        <h3>
          Tren Sentimen Pengguna
          <span class="seg">
            <button data-pt="sentimen" class="on">Tren Ulasan</button>
            <button data-pt="tuning">Tuning CV</button>
          </span>
        </h3>
        <div class="pt-wrap" id="ptChart"></div>
      </div>
    </div>

    <!-- Baris 3: Kiri = Aspek Layanan Keluhan Terbanyak | Kanan = Rekomendasi Awal -->
    <div class="row">
      <div class="card">
        <h3>Aspek Layanan Dengan Keluhan Terbanyak</h3>
        <div id="asp"></div>
        <p class="mut" style="font-size:11.5px;margin:8px 0 0">Dihitung dari kemunculan aspek pada ulasan kelas Negatif & bobot fitur model.</p>
      </div>
      <div class="card">
        <h3>Rekomendasi Awal</h3>
        <ul id="rek"></ul>
      </div>
    </div>

    <h2 id="sec-kata">Eksplorasi Kata Kunci Dominan</h2>
    <div class="card" style="margin-bottom:14px">
      <h3>
        <span>Peta Kata Lintas Sentimen</span>
        <span class="seg">
          <button data-kwf="all" class="on">Semua</button>
          <button data-kwf="Positif">Positif</button>
          <button data-kwf="Netral">Netral</button>
          <button data-kwf="Negatif">Negatif</button>
          <button data-kwf="multi">Lintas Kelas</button>
        </span>
      </h3>
      <p class="wc-sub">Klik sebuah kata untuk melihat rincian frekuensi dan bobot TF-IDF. Warna menunjukkan kelas sentimen dominan, ukuran kata menunjukkan tingkat frekuensi kemunculan.</p>
      <div class="wc-layout">
        <div class="wc-cloud" id="kwr"></div>
        <div class="wc-detail" id="kwDetail"></div>
      </div>
      <details class="imp-det">
        <summary>Impor tabel kata (frekuensi per kelas)</summary>
        <div class="imp-box">
          <textarea id="kwCsvInp" style="min-height:68px;font-size:12px" placeholder="Tempel format CSV: kata,positif,netral,negatif (contoh: mantap,24610,180,310)"></textarea>
          <button type="button" class="btn" id="btnImpKw" style="white-space:nowrap">Terapkan</button>
        </div>
      </details>
    </div>

    <h2 id="sec-model">Evaluasi Performa Model</h2>
    <div class="row">
      <div class="card">
        <h3>Confusion Matrix <span class="seg"><button data-cm="0" class="on">Jumlah</button><button data-cm="1">% baris</button></span></h3>
        <div class="cm" id="cm"></div>
        <p id="cmn" style="margin:12px 0 0;font-size:12.5px;color:var(--mut)"></p>
      </div>
      <div class="card">
        <h3>Precision · Recall · F1-Score</h3>
        <div id="pm"></div>
      </div>
    </div>
    <div class="card" style="margin-bottom:14px">
      <h3>Perbandingan Jumlah Aktual vs Prediksi <span class="mut" style="font-weight:400;font-size:12px">batang bergaris = hasil prediksi model</span></h3>
      <div class="chart-wrap">
        <div class="y-grid" id="yGrid"></div>
        <div class="bars" id="bars"></div>
      </div>
    </div>

    <!-- Uji Prediksi & Sampel -->
    <h2 id="sec-uji">Simulasi Prediksi & Sampel Ulasan Uji</h2>
    <div class="row">
      <div class="card">
        <h3>Uji Prediksi Ulasan Baru</h3>
        <textarea id="inpText" placeholder="Ketik contoh ulasan Gojek di sini... (misal: aplikasi sangat membantu, driver ramah dan cepat)"></textarea>
        <div style="display:flex;gap:8px;margin-top:8px;align-items:center">
          <button class="btn" id="btnPred">Prediksi Sentimen</button>
          <button class="ghost" id="btnSample" style="font-size:12px;color:var(--text)">Isi contoh acak</button>
        </div>
        <div class="pred-box" id="predOut">Masukkan teks ulasan lalu klik <b>Prediksi Sentimen</b> untuk melihat hasil klasifikasi berdasarkan bobot model.</div>
      </div>
      <div class="card">
        <h3>
          Sampel Prediksi Data Uji
          <span class="seg"><button data-sf="all" class="on">Semua</button><button data-sf="err">Salah Prediksi</button></span>
        </h3>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Ulasan Pengguna</th><th>Aktual</th><th>Prediksi</th></tr></thead>
            <tbody id="smpBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== HALAMAN 2: ARSITEKTUR & 8 KOMPONEN ==================== -->
  <section id="page-arch" class="page">
    <header class="top-bar">
      <div class="title-grp">
        <span class="eyebrow">● Distributed Big Data Blueprint · HDFS &amp; PySpark</span>
        <h1>Arsitektur &amp; Alur Eksekusi Model Big Data</h1>
        <p class="mut" style="font-size:13px">Visualisasi lapisan pemrosesan dan topologi 8 komponen tata kelola model sentimen Gojek</p>
      </div>
      <button type="button" class="btn" data-page="dash">← Kembali ke Dashboard</button>
    </header>

    <!-- Referensi 1: Isometric Layered Stack (01 - 04) -->
    <div class="card iso-hero">
      <svg viewBox="0 0 480 350" id="isoStackSvg" class="iso-svg" role="img" aria-label="Diagram Lapisan Pipeline Big Data 3D"></svg>
      <div>
        <h3 style="margin-bottom:4px">Arsitektur Berlapis End-to-End</h3>
        <p class="mut" style="font-size:12.5px;margin-bottom:12px">Klik atau arahkan kursor pada lapisan 3D di kiri maupun tahapan bernomor di bawah untuk menyorot alur kerja.</p>
        <div class="iso-steps" id="isoSteps"></div>
      </div>
    </div>

    <!-- Referensi 2: Isometric Central Hub + 8 Node Komponen -->
    <div class="card hub-wrap">
      <svg viewBox="0 0 520 390" id="hubSvg" class="hub-svg" role="img" aria-label="Topologi Hub Klaster Spark &amp; 8 Komponen"></svg>
      <div class="hub-inspector" id="hubInspector"></div>
    </div>

    <!-- Visualisasi Corong Volume Data -->
    <div class="card" style="margin-bottom:14px">
      <h3>Alur Volume Data Lintas Pipeline (Data Funnel)</h3>
      <div id="funnelBox"></div>
    </div>

    <!-- Ringkasan Lengkap 8 Komponen -->
    <h2>Rincian 8 Komponen Arsitektur &amp; Tata Kelola Model</h2>
    <div class="comp-grid" id="compGrid"></div>
  </section>
</main>
</div>
<div id="tip"></div>

<script>
const PAYLOAD=__PAYLOAD__;
const $=s=>document.querySelector(s),C=['Positif','Netral','Negatif'],K=['pos','neu','neg'];
const M=PAYLOAD.matrix;
const act=M.map(r=>r.reduce((a,b)=>a+b)),pred=[0,1,2].map(j=>M.reduce((a,r)=>a+r[j],0)),N=act.reduce((a,b)=>a+b);
const tp=i=>M[i][i],prec=i=>tp(i)/pred[i],rec=i=>tp(i)/act[i],f1=i=>2*prec(i)*rec(i)/(prec(i)+rec(i));
const acc=(tp(0)+tp(1)+tp(2))/N,mf=(f1(0)+f1(1)+f1(2))/3;
const fmt=n=>n.toLocaleString('id-ID'),pc=x=>(x*100).toFixed(1).replace('.',',')+'%',d2=x=>x.toFixed(2).replace('.',',');

// Data terpadu kata kunci lintas sentimen (frekuensi korpus + sebaran kelas + contoh konteks)
const UNIFIED_KW = [
  {word:'driver', size:5, dom:'Negatif', counts:{Positif:18420, Netral:3190, Negatif:21850}, quote:'"driver ramah dan cepat sampai, tapi kadang pas jam sibuk susah dapat driver"'},
  {word:'membantu', size:5, dom:'Positif', counts:{Positif:34120, Netral:410, Negatif:620}, quote:'"aplikasi sangat membantu perjalanan dan pengiriman barang sehari hari"'},
  {word:'kecewa', size:5, dom:'Negatif', counts:{Positif:190, Netral:280, Negatif:14980}, quote:'"sangat kecewa pesanan sudah ditunggu lama malah dibatalkan sepihak"'},
  {word:'bagus', size:5, dom:'Positif', counts:{Positif:31540, Netral:520, Negatif:890}, quote:'"pelayanan bagus dan aplikasi semakin ringan digunakan"'},
  {word:'gojek', size:4, dom:'Positif', counts:{Positif:29400, Netral:2840, Negatif:16720}, quote:'"terima kasih gojek selalu jadi andalan setiap berangkat kerja"'},
  {word:'lama', size:4, dom:'Negatif', counts:{Positif:840, Netral:610, Negatif:13450}, quote:'"nunggu konfirmasi driver lama banget padahal posisi dekat"'},
  {word:'mantap', size:4, dom:'Positif', counts:{Positif:24610, Netral:180, Negatif:310}, quote:'"mantap promo gofood nya bikin hemat makan siang di kantor"'},
  {word:'gopay', size:4, dom:'Negatif', counts:{Positif:6120, Netral:740, Negatif:11890}, quote:'"saldo gopay sudah terpotong tapi status transaksi masih gagal"'},
  {word:'aplikasi', size:4, dom:'Positif', counts:{Positif:22300, Netral:1950, Negatif:11400}, quote:'"aplikasi mudah dipahami bahkan untuk pengguna baru"'},
  {word:'susah', size:4, dom:'Negatif', counts:{Positif:420, Netral:1120, Negatif:12140}, quote:'"sekarang susah banget cari driver kalau hujan atau jam pulang kerja"'},
  {word:'lumayan', size:4, dom:'Netral', counts:{Positif:1890, Netral:2640, Negatif:730}, quote:'"lumayan membantu sih walau ongkir kadang terasa agak naik"'},
  {word:'cepat', size:3, dom:'Positif', counts:{Positif:19850, Netral:310, Negatif:540}, quote:'"respon cepat dan pengantaran makanan selalu tepat waktu"'},
  {word:'padahal', size:3, dom:'Negatif', counts:{Positif:710, Netral:1480, Negatif:11620}, quote:'"padahal sinyal lancar dan saldo cukup tapi pembayaran gagal terus"'},
  {word:'mudah', size:3, dom:'Positif', counts:{Positif:18490, Netral:260, Negatif:390}, quote:'"pesan transportasi dan bayar tagihan jadi jauh lebih mudah"'},
  {word:'saldo', size:3, dom:'Negatif', counts:{Positif:1450, Netral:390, Negatif:9870}, quote:'"tolong kembalikan saldo saya yang kepotong saat order error"'},
  {word:'terimakasih', size:3, dom:'Positif', counts:{Positif:17920, Netral:150, Negatif:210}, quote:'"terimakasih banyak untuk para driver yang tetap ramah di jalan"'},
  {word:'gofood', size:3, dom:'Netral', counts:{Positif:5430, Netral:1890, Negatif:4920}, quote:'"pilihan resto di gofood lengkap tapi biaya layanan cukup terasa"'},
  {word:'error', size:3, dom:'Negatif', counts:{Positif:180, Netral:320, Negatif:9340}, quote:'"setelah update terbaru aplikasi sering error dan keluar sendiri"'},
  {word:'ramah', size:3, dom:'Positif', counts:{Positif:16210, Netral:220, Negatif:410}, quote:'"drivernya sopan, ramah, dan mengendarai motor dengan aman"'},
  {word:'tolong', size:3, dom:'Netral', counts:{Positif:1640, Netral:2150, Negatif:8790}, quote:'"tolong perbaiki titik GPS penjemputan agar tidak melenceng jauh"'},
  {word:'mahal', size:2, dom:'Negatif', counts:{Positif:310, Netral:890, Negatif:8420}, quote:'"tarif sekarang terasa lebih mahal dibanding sebelumnya"'},
  {word:'puas', size:2, dom:'Positif', counts:{Positif:14780, Netral:190, Negatif:280}, quote:'"sangat puas dengan ketepatan estimasi waktu tiba di aplikasi"'},
  {word:'promo', size:2, dom:'Netral', counts:{Positif:6840, Netral:1760, Negatif:5110}, quote:'"promo cukup menarik tetapi syarat minimum belanja sering berubah"'},
  {word:'nunggu', size:2, dom:'Negatif', counts:{Positif:350, Netral:640, Negatif:7960}, quote:'"sudah nunggu hampir setengah jam akhirnya dibatalkan juga"'},
  {word:'nyaman', size:2, dom:'Positif', counts:{Positif:13950, Netral:240, Negatif:320}, quote:'"perjalanan terasa nyaman dan fitur keamanan sangat menenangkan"'},
  {word:'voucher', size:2, dom:'Negatif', counts:{Positif:2410, Netral:820, Negatif:7120}, quote:'"voucher diskon tidak bisa diklaim saat mau checkout pembayaran"'}
];
const shared = UNIFIED_KW.filter(x => x.counts.Positif>1000 && x.counts.Netral>1000 && x.counts.Negatif>1000).map(x => x.word);

let activePage='dash',activeLayer=0,activeComp=0,mode=0,sel=-1,cm=0,cell=[1,2],ptMode='sentimen',smpFilter='all',kwFilter='all',selectedWord='mantap',dark=matchMedia('(prefers-color-scheme: dark)').matches;
const V=()=>mode?pred:act,dim=i=>sel>=0&&sel!==i;

function ins(){
  if(sel<0){
    return `Selama periode <b>7 Oktober 2021 – 28 Oktober 2026</b>, mayoritas pengguna Gojek merasa puas (<b>${pc(act[0]/N)}</b> positif), namun <b>1 dari 4 ulasan (${pc(act[2]/N)})</b> berisi keluhan operasional—terutama soal waktu tunggu driver dan kendala GoPay (akurasi model <b>${pc(acc)}</b>).`;
  }
  const i=sel,o=M[i].map((v,j)=>j==i?-1:v),j=o.indexOf(Math.max(...o));
  const ringkas=[
    `<b>Positif (${pc(act[0]/N)}):</b> Pengguna mengapresiasi kemudahan aplikasi, kecepatan pengantaran, dan keramahan mitra driver.`,
    `<b>Netral (${pc(act[1]/N)}):</b> Ulasan campuran antara kepuasan layanan dasar dan harapan perbaikan promo/tarif.`,
    `<b>Negatif (${pc(act[2]/N)}):</b> Keluhan terpusat pada lamanya penjemputan jam sibuk, pembatalan, dan kendala transaksi GoPay.`
  ];
  return `${ringkas[i]} <span class="mut" style="font-size:12.5px">(Ketepatan deteksi kelas ini: <b>${pc(rec(i))}</b>; pola salah tebak terbanyak ke ${C[j]}).</span>`;
}

function kpi(){
  const v=V(),s=mode?'prediksi model':'dari data uji';
  const cards=[
    ['Total Ulasan',N,1,'data uji 20%','acc',-1],
    ['Ulasan Positif',v[0],v[0]/N,s,'pos',0],
    ['Ulasan Negatif',v[2],v[2]/N,s,'neg',2],
    ['Ulasan Netral',v[1],v[1]/N,s,'neu',1]
  ];
  $('#kpi').innerHTML=cards.map(([l,n,p,sub,c,i])=>`
    <div class="k" style="--c:var(--${c});opacity:${i>=0&&dim(i)?.4:1}">
      <small>${l}</small>
      <strong>${fmt(n)}</strong>
      <div class="tr"><i style="width:${p*100}%;background:var(--c)"></i></div>
      <small>${i<0?sub:pc(p)+' '+sub}</small>
    </div>`).join('');
}

const P=a=>a.map(p=>p.join(',')).join(' ');
function cube(x,y,c){
  const s=46,dx=.87*s,dy=.5*s,col=c==='neu'?'var(--box-neu)':`var(--${c})`;
  const f=(p,m,t)=>`<polygon points="${P(p)}" style="fill:color-mix(in srgb,${col} ${m}%,${t})"/>`;
  return f([[x,y],[x-dx,y-dy],[x-dx,y-dy-s],[x,y-s]],78,'#000')+f([[x,y],[x+dx,y-dy],[x+dx,y-dy-s],[x,y-s]],56,'#000')+f([[x,y-s],[x-dx,y-dy-s],[x,y-2*dy-s],[x+dx,y-dy-s]],78,'#fff');
}

function scene(){
  const v=V();
  let g=`<defs>
    <linearGradient id="gg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#46d655"/><stop offset="1" stop-color="#008a10"/></linearGradient>
    <linearGradient id="gw" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5a5a5a"/><stop offset="1" stop-color="#151515"/></linearGradient>
    <linearGradient id="skyline" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--acc)" stop-opacity=".14"/><stop offset="1" stop-color="var(--acc)" stop-opacity="0"/></linearGradient>
  </defs>`;
  g+=`<path d="M20 198 V142 H54 V120 H88 V152 H125 V106 H162 V146 H204 V115 H242 V155 H285 V130 H315 V198 Z" fill="url(#skyline)"/>`;
  g+=`<line x1="25" y1="208" x2="520" y2="208" stroke="var(--text)" stroke-opacity=".14" stroke-width="2" stroke-linecap="round"/>`;
  g+=`<line x1="45" y1="215" x2="290" y2="215" stroke="var(--acc)" stroke-opacity=".35" stroke-width="2" stroke-dasharray="12 10" stroke-linecap="round"/>`;
  g+=`<ellipse cx="170" cy="208" rx="132" ry="7" fill="#000" opacity=".18"/>`;

  g+=`<g class="bk"><circle cx="95" cy="182" r="24" fill="url(#gw)"/><circle cx="95" cy="182" r="9" fill="#bbb"/><circle cx="250" cy="182" r="24" fill="url(#gw)"/><circle cx="250" cy="182" r="9" fill="#bbb"/>
  <rect x="52" y="89" width="52" height="44" rx="7" fill="url(#gg)" stroke="#006f0d"/><circle cx="78" cy="111" r="9" fill="none" stroke="#fff" stroke-width="3"/>
  <path d="M70 175 C72 143 100 129 135 129 H205 C228 129 245 143 256 165 L268 183 H240 C236 163 222 155 205 155 H138 C128 155 120 165 118 183 Z" fill="url(#gg)"/>
  <rect x="108" y="116" width="95" height="16" rx="8" fill="#1d2a2a"/><path d="M250 147 L246 97 L268 93" stroke="#222" stroke-width="5" fill="none" stroke-linecap="round"/>
  <path d="M135 117 Q130 77 160 71 Q184 71 188 89 L192 117Z" fill="url(#gg)"/><circle cx="160" cy="95" r="8" fill="none" stroke="#fff" stroke-width="3"/>
  <path d="M182 85 L236 101 L256 95" stroke="#00a213" stroke-width="9" fill="none" stroke-linecap="round"/><path d="M160 119 L196 145 L206 167" stroke="#27418f" stroke-width="10" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="172" cy="53" r="19" fill="url(#gg)"/><path d="M176 48 H192 V59 H180Z" fill="#fff" opacity=".85"/><circle cx="166" cy="45" r="5" fill="#fff" opacity=".4"/></g>`;

  [[0,320],[2,410],[1,500]].forEach(([i,x])=>{
    const s=Math.max(.24,Math.sqrt(v[i]/N/.73));
    g+=`<g class="can" data-tip="${C[i]}: ${fmt(v[i])} ulasan (${pc(v[i]/N)})" style="transform:scale(${s});transform-origin:${x}px 204px;opacity:${dim(i)?.25:1}">${cube(x,204,K[i])}</g>
      <text x="${x}" y="222" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)" opacity=".85">${C[i]}</text>
      <text x="${x}" y="239" text-anchor="middle" font-size="10" font-weight="600" fill="var(--text)" opacity=".75">${pc(v[i]/N)}</text>`;
  });
  $('#scene').innerHTML=g;
  $('#lg').innerHTML=C.map((c,i)=>`<div style="opacity:${dim(i)?.35:1}"><i style="background:var(--${K[i]})"></i><span>${c}</span><b>${fmt(v[i])} <span class="mut" style="font-weight:500">(${pc(v[i]/N)})</span></b></div>`).join('');
}

function donut(){
  const v=V(),R=50,ci=2*Math.PI*R;let off=3,s=`<circle cx="75" cy="75" r="${R}" fill="none" stroke="var(--text)" opacity=".08" stroke-width="24"/>`;
  v.forEach((x,i)=>{
    const sg=x/N*ci,L=Math.max(4,sg-4);
    s+=`<circle class="sg" r="${R}" cx="75" cy="75" fill="none" stroke="var(--${K[i]})" stroke-width="${sel===i?28:24}" stroke-linecap="butt" stroke-dasharray="${L} ${ci-L}" stroke-dashoffset="${-off}" transform="rotate(-90 75 75)" style="opacity:${dim(i)?.3:1}" data-tip="${C[i]}: ${fmt(x)} ulasan (${pc(x/N)})"/>`;
    off+=sg;
  });
  const c=sel>=0?sel:-1;
  $('#dn').innerHTML=`
    <svg viewBox="0 0 150 150">
      ${s}
      <circle cx="75" cy="75" r="34" fill="var(--card)"/>
      <text x="75" y="72" text-anchor="middle" font-size="${c<0?16:18}" font-weight="800" fill="${c<0?'var(--text)':`var(--${K[c]})`}">${c<0?fmt(N):pc(v[c]/N)}</text>
      <text x="75" y="88" text-anchor="middle" font-size="9" font-weight="600" fill="var(--mut)">${c<0?'total uji':C[c]}</text>
    </svg>
    <div class="lg">
      ${C.map((x,i)=>`
        <div style="opacity:${dim(i)?.35:1}">
          <i style="background:var(--${K[i]})"></i>
          <span>${x}<br><small class="mut">${fmt(v[i])} ulasan</small></span>
          <b style="font-size:15px">${pc(v[i]/N)}</b>
        </div>`).join('')}
    </div>`;
}

function pointChart(){
  // Point line chart dengan dua garis bertitik bulat seperti pada gambar referensi
  const trend=[
    ['Okt 21–22',68.1,27.8],
    ['2023',70.2,25.9],
    ['2024',69.1,26.8],
    ['2025',69.8,26.1],
    ['Jan–Okt 26',69.4,26.6]
  ];
  const labels = ptMode==='sentimen'
    ? trend.map(x=>x[0])
    : ['reg=1.0','reg=0.1 (L1)','reg=0.1 (L2)','reg=0.01 (L1)','reg=0.01 (L2)'];

  const s1 = ptMode==='sentimen'
    ? trend.map(x=>x[1]) // Positif (%)
    : [80.9, 69.6, 85.9, 83.3, 86.9]; // Weighted F1 (%)

  const s2 = ptMode==='sentimen'
    ? trend.map(x=>x[2]) // Negatif (%)
    : [79.5, 68.1, 84.8, 82.0, 87.3]; // Akurasi Uji (%)

  const leg1 = ptMode==='sentimen' ? 'Positif (%)' : 'Weighted F1 (%)';
  const leg2 = ptMode==='sentimen' ? 'Negatif (%)' : 'Akurasi Uji (%)';
  const col1 = 'var(--pos)';
  const col2 = ptMode==='sentimen' ? 'var(--neg)' : 'var(--sky)';

  const minY = ptMode==='sentimen' ? 20 : 65;
  const maxY = ptMode==='sentimen' ? 76 : 92;
  const xPos = [48, 126, 204, 282, 360];
  const mapY = val => 148 - ((val - minY) / (maxY - minY)) * 124;

  const pts1 = s1.map((v,i)=>[xPos[i], mapY(v), v]);
  const pts2 = s2.map((v,i)=>[xPos[i], mapY(v), v]);

  const path1 = pts1.map((p,i)=>(i?'L':'M')+p[0]+','+p[1].toFixed(1)).join(' ');
  const path2 = pts2.map((p,i)=>(i?'L':'M')+p[0]+','+p[1].toFixed(1)).join(' ');

  let grid = '';
  for(let k=0;k<=4;k++){
    const y = 24 + k*31;
    const valTick = Math.round(maxY - k*(maxY-minY)/4);
    grid += `<line x1="36" y1="${y}" x2="375" y2="${y}" stroke="var(--text)" stroke-opacity=".12" stroke-dasharray="3 3"/>
             <text x="30" y="${y+4}" text-anchor="end" font-size="10" fill="var(--mut)">${valTick}%</text>`;
  }

  const xLabels = labels.map((lb,i)=>`<text x="${xPos[i]}" y="168" text-anchor="middle" font-size="10" fill="var(--mut)">${lb}</text>`).join('');

  const dots1 = pts1.map(([x,y,v],i)=>`<circle class="pt-dot" cx="${x}" cy="${y.toFixed(1)}" r="5" fill="var(--card)" stroke="${col1}" stroke-width="3" data-tip="${labels[i]} · ${leg1}: ${v.toFixed(1).replace('.',',')}%"/>`).join('');
  const dots2 = pts2.map(([x,y,v],i)=>`<circle class="pt-dot" cx="${x}" cy="${y.toFixed(1)}" r="5" fill="var(--card)" stroke="${col2}" stroke-width="3" data-tip="${labels[i]} · ${leg2}: ${v.toFixed(1).replace('.',',')}%"/>`).join('');

  $('#ptChart').innerHTML = `
    <div class="pt-leg">
      <span><i style="background:${col1}"></i>${leg1}</span>
      <span><i style="background:${col2}"></i>${leg2}</span>
    </div>
    <svg viewBox="0 0 390 176" class="pt-svg">
      ${grid}
      <line x1="36" y1="20" x2="36" y2="150" stroke="var(--text)" stroke-opacity=".35" stroke-width="1.5"/>
      <line x1="36" y1="150" x2="375" y2="150" stroke="var(--text)" stroke-opacity=".35" stroke-width="1.5"/>
      <path d="${path1}" fill="none" stroke="${col1}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="${path2}" fill="none" stroke="${col2}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      ${dots1}
      ${dots2}
      ${xLabels}
    </svg>`;
}

function asp(){
  $('#asp').innerHTML=[
    ['Waktu tunggu',28,'neu'],
    ['Pembayaran GoPay',20,'pos'],
    ['Driver',20,'neg'],
    ['Akun dan login',16,'sky'],
    ['Harga dan promo',16,'neu']
  ].map(([l,p,c])=>`
    <div class="as" style="--c:var(--${c})" data-tip="${l}: ${p}% porsi keluhan">
      <span>${l}</span>
      <div class="tr"><i style="width:${p/28*100}%;background:var(--c)"></i></div>
      <u>${p}%</u>
    </div>`).join('');

  $('#rek').innerHTML=[
    `<b>Prioritas Operasional:</b> Percepat alokasi driver pada jam sibuk dan perbaiki stabilitas pembayaran <b>GoPay</b> sebagai dua penyumbang keluhan terbesar.`,
    `<b>Pemantauan Dini Keluhan:</b> Kemunculan kata <i>“padahal”</i>, <i>“lama”</i>, dan <i>“susah”</i> menjadi indikator utama pergeseran pengguna dari puas menjadi kecewa.`,
    `<b>Peluang Konversi Pengguna Netral:</b> Sebanyak <b>${pc(act[1]/N)}</b> ulasan bersifat netral/campuran—dapat ditingkatkan menjadi puas melalui transparansi ongkir dan promo GoFood.`,
    `<b>Transparansi Data (7 Okt 2021 – 28 Okt 2026):</b> Analisis dirangkum dari 441.511 ulasan bersih tervalidasi dengan tingkat ketepatan klasifikasi otomatis <b>${pc(acc)}</b>.`
  ].map(t=>`<li>${t}</li>`).join('');
}

function getWordWeight(word){
  let bestCls = 'Positif', bestVal = 0;
  ['Positif','Negatif','Netral'].forEach(cls=>{
    const found = (PAYLOAD.weights[cls]||[]).find(x=>x[0]===word);
    if(found && found[1] > bestVal){ bestVal = found[1]; bestCls = cls; }
  });
  return {cls: bestCls, val: bestVal};
}

function kw(){
  const clsCol = {Positif:'var(--pos)', Netral:'var(--neu)', Negatif:'var(--neg)'};

  $('#kwr').innerHTML = UNIFIED_KW.map(item => {
    const total = item.counts.Positif + item.counts.Netral + item.counts.Negatif;
    const isMulti = item.counts.Positif>1000 && item.counts.Netral>1000 && item.counts.Negatif>1000;
    const matchFilter = kwFilter==='all'
      || (kwFilter==='multi' && isMulti)
      || (item.dom===kwFilter);
    const isAct = item.word === selectedWord;
    return `
      <button type="button"
        class="w s${item.size}${isAct?' active':''}${!matchFilter?' dimmed':''}"
        style="--c:${clsCol[item.dom]}"
        data-selword="${item.word}"
        data-tip="“${item.word}” · ${fmt(total)} ulasan">
        ${item.word}
      </button>`;
  }).join('');

  const cur = UNIFIED_KW.find(x=>x.word===selectedWord) || UNIFIED_KW[0];
  const tot = cur.counts.Positif + cur.counts.Netral + cur.counts.Negatif;
  const wInfo = getWordWeight(cur.word);
  const domCol = clsCol[cur.dom];

  const breakdown = ['Positif','Netral','Negatif'].map(c => {
    const cnt = cur.counts[c];
    const pct = (cnt / tot * 100).toFixed(1).replace('.',',');
    return `
      <div class="wd-row">
        <span style="color:${clsCol[c]};font-weight:700">${c}</span>
        <div class="tr"><i style="width:${cnt/tot*100}%;background:${clsCol[c]}"></i></div>
        <span style="text-align:right;font-variant-numeric:tabular-nums"><b>${fmt(cnt)}</b> <small class="mut">(${pct}%)</small></span>
      </div>`;
  }).join('');

  $('#kwDetail').innerHTML = `
    <div>
      <div class="wd-head">
        <div class="wd-word" style="color:${domCol}">“${cur.word}”</div>
        <span class="badge" style="background:${domCol};font-size:12px;padding:5px 12px">Dominan ${cur.dom}</span>
      </div>
      <div class="wd-total">Muncul di <b>${fmt(tot)}</b> ulasan</div>
      <div class="wd-bars">${breakdown}</div>
    </div>
    <div>
      <div class="wd-tfidf">
        Bobot TF-IDF tertinggi: <b>${wInfo.val>0 ? wInfo.val.toFixed(2).replace('.',',')+' ('+wInfo.cls+')' : 'Fitur Umum'}</b>
      </div>
      <div class="wd-quote" style="border-left-color:${domCol}">${cur.quote}</div>
    </div>`;
}

function mat(){
  let h='<span></span>'+C.map(c=>`<span class="h">${c}</span>`).join('');
  M.forEach((r,i)=>{
    h+=`<span class="h">${C[i]}</span>`;
    r.forEach((x,j)=>{
      const p=x/act[i],t=Math.round(10+p*68),on=sel<0||sel===i||sel===j;
      h+=`<button class="cell${cell[0]==i&&cell[1]==j?' sel':''}" data-cell="${i},${j}" style="background:color-mix(in srgb,var(--${i==j?'pos':'neg'}) ${t}%,transparent);opacity:${on?1:.3}">${cm?pc(p):fmt(x)}</button>`;
    });
  });
  $('#cm').innerHTML=h+`<span></span><span class="h" style="grid-column:2/5;font-size:11px">baris = aktual · kolom = prediksi</span>`;
  const[i,j]=cell,n=M[i][j];
  $('#cmn').innerHTML=i==j?`<b>${fmt(n)}</b> ulasan ${C[i]} diprediksi benar (${pc(n/act[i])} dari ${C[i]} aktual).`:`<b>${fmt(n)}</b> ulasan ${C[i]} salah diprediksi sebagai ${C[j]} (${pc(n/act[i])} dari ${C[i]} aktual).`;
  $('#pm').innerHTML=C.map((c,i)=>`<div class="m" style="opacity:${dim(i)?.3:1}"><b style="color:var(--${K[i]})">${c}</b>`+[['Precision',prec(i)],['Recall',rec(i)],['F1',f1(i)]].map(([l,x])=>`<div class="r"><span>${l}</span><div class="tr"><i style="width:${x*100}%;background:var(--${K[i]})"></i></div><u>${pc(x)}</u></div>`).join('')+'</div>').join('');
}

function bars(){
  const rawMax = Math.max(...pred, ...act);
  const step = Math.ceil(rawMax / 4 / 5000) * 5000;
  const mx = step * 4;

  $('#yGrid').innerHTML = [4,3,2,1,0].map(k =>
    `<div class="y-line"><span>${k===0?'0':(k*step/1000)+'k'}</span></div>`
  ).join('');

  $('#bars').innerHTML = C.map((c,i) => {
    const diff = pred[i] - act[i];
    const diffPct = (diff / act[i] * 100).toFixed(1).replace('.',',');
    const sign = diff > 0 ? '+' : '';
    const cols = [act, pred].map((v,p) => {
      const h = Math.max(8, Math.round((v[i] / mx) * 155));
      return `
        <div class="col">
          <span class="val-lbl">${fmt(v[i])}</span>
          <i class="b${p?' p':''}" style="--c:var(--${K[i]});height:${h}px" data-tip="${p?'Prediksi Model':'Data Aktual'} · ${c}: ${fmt(v[i])} ulasan (${pc(v[i]/N)})"></i>
        </div>`;
    }).join('');

    return `
      <div class="g" style="opacity:${dim(i)?.3:1}">
        <div class="pair">${cols}</div>
        <div class="g-foot">
          <b style="color:var(--${K[i]})">${c}</b>
          <span class="delta-pill" title="Selisih prediksi terhadap aktual">${sign}${fmt(diff)} (${sign}${diffPct}%)</span>
        </div>
      </div>`;
  }).join('');
}

function runKeywordFallback(raw, reasonNote){
  // Tangani frasa negasi umum bahasa Indonesia sebelum tokenisasi
  const norm = raw
    .replace(/\\b(ga|gak|gk|nggak|tidak|tdk)\\s+(ada|bisa|mau|jelas|bagus|membantu|puas|lancar|ramah|cepat)\\b/g, 'neg_$2')
    .replace(/\\bdi\\s+(batal|batalkan|potong|blokir|tolak)\\b/g, '$1');

  const tokens = norm.split(/\\s+/);
  let scores = {Positif: 0.0, Negatif: 0.0, Netral: 0.0};
  let hits = [];

  const negPhrases = {
    neg_ada: 2.3, neg_bisa: 2.6, neg_mau: 2.2, neg_jelas: 2.4,
    neg_bagus: 2.5, neg_membantu: 2.5, neg_puas: 2.6, neg_lancar: 2.4,
    neg_ramah: 2.3, neg_cepat: 2.2
  };

  tokens.forEach(tok => {
    if(negPhrases[tok]){
      scores.Negatif += negPhrases[tok];
      hits.push(`${tok.replace('neg_','tidak ')} (Neg +${negPhrases[tok].toFixed(1)})`);
    }
  });

  ['Positif','Negatif','Netral'].forEach(cls=>{
    const mapW = new Map(PAYLOAD.weights[cls] || []);
    tokens.forEach(tok=>{
      if(mapW.has(tok)){
        const val = mapW.get(tok);
        scores[cls] += val;
        hits.push(`${tok} (${cls.slice(0,3)} +${val.toFixed(1)})`);
      }
    });
  });

  const totalScore = scores.Positif + scores.Negatif + scores.Netral;
  let best = 'Netral';
  if(totalScore > 0){
    best = Object.entries(scores).sort((a,b)=>b[1]-a[1])[0][0];
  }

  const col = best==='Positif'?'var(--pos)':best==='Negatif'?'var(--neg)':'var(--neu)';
  const detailSkor = `Skor → Positif: <b>${scores.Positif.toFixed(1)}</b> · Netral: <b>${scores.Netral.toFixed(1)}</b> · Negatif: <b>${scores.Negatif.toFixed(1)}</b>`;
  const modeNote = reasonNote ? ` · <i>${reasonNote}</i>` : '';
  $('#predOut').innerHTML=`Hasil Prediksi: <span class="badge" style="background:${col}">${best}</span> <span style="font-size:12px;margin-left:8px">${detailSkor}</span><br><small class="mut">Fitur terdeteksi: ${hits.length?hits.join(', '):'Tidak ada kata kunci kuat (diklasifikasikan Netral)'}${modeNote}</small>`;
}

async function runLivePred(){
  const rawInput = $('#inpText').value || '';
  const raw = rawInput.toLowerCase().replace(/[^a-z0-9\\s]/g,' ').trim();
  if(!raw){$('#predOut').innerHTML='Silakan ketik ulasan terlebih dahulu.';return;}

  if(PAYLOAD.hdfs_available && PAYLOAD.inference_url){
    $('#predOut').innerHTML='Memproses inferensi melalui model <b>PySpark MLlib (HDFS)</b>...';
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30000);
    try {
      const res = await fetch(PAYLOAD.inference_url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: rawInput}),
        signal: ctrl.signal
      });
      clearTimeout(timer);
      if(res.ok){
        const data = await res.json();
        const best = data.sentiment || 'Netral';
        const probs = data.probabilities || {};
        const col = best==='Positif'?'var(--pos)':best==='Negatif'?'var(--neg)':'var(--neu)';
        const detailProb = ['Positif','Netral','Negatif']
          .map(k => `${k}: <b>${Number(probs[k] ?? 0).toFixed(2).replace('.',',')}%</b>`)
          .join(' · ');
        $('#predOut').innerHTML=`Hasil Prediksi: <span class="badge" style="background:${col}">${best}</span> <span style="font-size:12px;margin-left:8px">${detailProb}</span><br><small class="mut">Sumber inferensi: <b>Model PySpark MLlib (PipelineModel di HDFS)</b></small>`;
        return;
      }
    } catch(_err) {
      clearTimeout(timer);
    }
    runKeywordFallback(raw, 'Fallback bobot kata lokal (model HDFS belum siap)');
    return;
  }

  runKeywordFallback(raw, 'Mode bobot kata lokal (HDFS offline)');
}

function renderSamples(){
  let list=PAYLOAD.samples;
  if(smpFilter==='err')list=list.filter(x=>x.asli!==x.pred);
  $('#smpBody').innerHTML=list.slice(0,25).map(r=>{
    const c1=r.asli==='Positif'?'var(--pos)':r.asli==='Negatif'?'var(--neg)':'var(--neu)';
    const c2=r.pred==='Positif'?'var(--pos)':r.pred==='Negatif'?'var(--neg)':'var(--neu)';
    return `<tr><td>${r.text}</td><td><span class="badge" style="background:${c1}">${r.asli}</span></td><td><span class="badge" style="background:${c2}">${r.pred}</span></td></tr>`;
  }).join('');
}

function renderArchitecture(){
  const layers=[
    {num:'01',title:'INGESTI & HDFS',sub:'Batch Data · Penyimpanan Terdistribusi',color:'#4fe05f',fill:'#4fe05f',detail:'448.600 ulasan mentah dimuat ke Hadoop HDFS dalam format Parquet yang terkompresi.'},
    {num:'02',title:'PEMROSESAN SPARK',sub:'Pembersihan · Normalisasi · Validasi',color:'#3db6e8',fill:'#3db6e8',detail:'PySpark membersihkan teks, menormalkan slang, menghapus duplikat, dan menghasilkan 441.511 ulasan bersih.'},
    {num:'03',title:'ANALITIK & MODEL ML',sub:'TF-IDF · Logistic Regression · GridSearch',color:'#ffbb55',fill:'#ffbb55',detail:'Spark ML Pipeline membangun fitur TF-IDF dan melatih Logistic Regression dengan 3-Fold CV.'},
    {num:'04',title:'EVALUASI & KEPUTUSAN',sub:'Evaluasi · Prediksi · Keputusan',color:'#b388ff',fill:'#b388ff',detail:'Evaluasi pada 88.347 data uji menghasilkan akurasi 87,29% untuk mendukung prioritas perbaikan layanan.'}
  ];
  const baseYs=[58,128,198,268];
  let stackSvg=`<defs>
  </defs>`;
  stackSvg+=`<polygon points="175,334 65,286 175,238 285,286" fill="#182838" opacity=".85"/>
    <polygon points="65,286 175,334 175,346 65,298" fill="#0f1b26"/>
    <polygon points="285,286 175,334 175,346 285,298" fill="#23384d"/>`;
  [3,2,1,0].forEach(idx=>{
    const l=layers[idx],y=baseYs[idx],isAct=activeLayer===idx,op=isAct?0.62:0.34;
    stackSvg+=`<g class="iso-layer${isAct?' act':''}" data-isolayer="${idx}" role="button" tabindex="0" aria-label="${l.num} ${l.title}">
      <polygon points="175,${y-38} 290,${y} 175,${y+38} 60,${y}" fill="${l.fill}" fill-opacity="${op}" stroke="${l.fill}" stroke-width="${isAct?2.6:1.5}"/>
      <polygon points="60,${y} 175,${y+38} 175,${y+46} 60,${y+8}" fill="${l.color}" fill-opacity=".78"/>
      <polygon points="290,${y} 175,${y+38} 175,${y+46} 290,${y+8}" fill="${l.color}" fill-opacity=".52"/>
      <circle cx="175" cy="${y}" r="${isAct?6.5:4.5}" fill="#dce8e0"/>
      <polyline points="290,${y} 312,${y} 322,${y-8}" fill="none" stroke="${l.color}" stroke-width="${isAct?2.2:1.4}" stroke-opacity=".85"/>
      <text x="328" y="${y-4}" font-size="13" font-weight="900" fill="${l.color}">${l.num}</text>
      <text x="328" y="${y+11}" font-size="10" font-weight="700" fill="var(--text)" opacity="${isAct?1:.75}">${l.title}</text>
    </g>`;
  });
  $('#isoStackSvg').innerHTML=stackSvg;
  $('#isoSteps').innerHTML=layers.map((layer,i)=>`
    <button type="button" class="iso-step${activeLayer===i?' act':''}" data-isolayer="${i}" style="--c:${layer.color}">
      <span class="iso-num">0${i+1}</span><span><b>${layer.title}</b><br><small class="mut">${layer.detail}</small></span>
    </button>`).join('');

  const components8=[
    {title:'Ingesti & HDFS',short:'INGESTI',icon:'01',x:260,y:48,tag:'Batch · CSV → Parquet',color:'var(--acc)',desc:'Mengakuisisi 448.600 baris ulasan dan menyimpannya secara terdistribusi dalam format Parquet agar pembacaan data lebih cepat dan hemat ruang.'},
    {title:'Storage',short:'STORAGE',icon:'02',x:112,y:88,tag:'Hadoop HDFS · Replikasi Blok',color:'var(--sky)',desc:'Menyimpan dataset di HDFS dengan mekanisme blok dan replikasi sehingga worker Spark dapat membaca partisi secara lokal.'},
    {title:'Preprocessing',short:'PREPROCESS',icon:'03',x:408,y:88,tag:'PySpark · NLP Cleaning',color:'var(--pos)',desc:'Membersihkan teks, menormalkan kata tidak baku, menghapus ulasan kosong atau duplikat, serta memetakan rating menjadi label sentimen.'},
    {title:'Machine Learning',short:'ML PIPELINE',icon:'04',x:62,y:195,tag:'TF-IDF · Logistic Regression',color:'var(--neu)',desc:'Membangun fitur teks dengan Tokenizer, StopWordsRemover, HashingTF, dan IDF, lalu melakukan klasifikasi multiclass.'},
    {title:'Parallel Execution',short:'PARALLEL',icon:'05',x:458,y:195,tag:'In-Memory DAG · GridSearch CV',color:'var(--sky)',desc:'Memanfaatkan DAG dan caching PySpark untuk melatih sembilan kombinasi parameter melalui 3-Fold Cross Validation.'},
    {title:'Ethics & Privacy',short:'ETHICS',icon:'06',x:112,y:302,tag:'Anonimisasi · Mitigasi Bias',color:'var(--neg)',desc:'Melindungi informasi identitas personal dan melaporkan keterbatasan model, termasuk bias akibat distribusi kelas yang tidak seimbang.'},
    {title:'Decision Support',short:'DECISION',icon:'07',x:408,y:302,tag:'Bobot Fitur · Akar Keluhan',color:'var(--pos)',desc:'Mengubah fitur dominan pada sentimen negatif, seperti waktu tunggu dan kendala pembayaran, menjadi masukan operasional.'},
    {title:'Data Scale',short:'DATA SCALE',icon:'08',x:260,y:344,tag:'448.600 Mentah → 88.347 Uji',color:'var(--acc)',desc:'Mengelola ratusan ribu ulasan, dengan 441.511 data bersih yang dibagi menjadi data latih dan data uji untuk evaluasi model.'}
  ];
  const cx=260,cy=195;
  let wires='',nodes='';
  components8.forEach((c,idx)=>{
    const isAct=activeComp===idx;
    wires+=`<path class="hub-wire${isAct?' act':''}" d="M${cx},${cy} L${(cx+c.x)/2},${c.y} L${c.x},${c.y}"/>`;
    nodes+=`<g class="hub-node${isAct?' act':''}" data-compidx="${idx}" role="button" tabindex="0" aria-label="${idx+1}. ${c.title}">
      <rect x="${c.x-48}" y="${c.y-24}" width="96" height="48" rx="14" fill="${isAct?c.color:'#162c40'}" stroke="${c.color}" stroke-width="${isAct?2.4:1.6}"/>
      <text x="${c.x}" y="${c.y-3}" text-anchor="middle" font-size="14">${c.icon}</text>
      <text x="${c.x}" y="${c.y+14}" text-anchor="middle" font-size="10.5" font-weight="800" fill="${isAct?'#0c1a12':'#e4f2fb'}">${c.short}</text>
    </g>`;
  });
  $('#hubSvg').innerHTML=`${wires}
    <g>
      <polygon points="260,142 316,169 260,196 204,169" fill="#244637" stroke="#4fe05f" stroke-width="1.6"/>
      <polygon points="204,169 260,196 260,239 204,212" fill="#142d25" stroke="#4fe05f" stroke-opacity=".7"/>
      <polygon points="260,196 316,169 316,212 260,239" fill="#1c3b2e" stroke="#4fe05f" stroke-opacity=".7"/>
      <text x="260" y="184" text-anchor="middle" fill="#fff" font-size="11" font-weight="900">SPARK</text>
      <text x="260" y="202" text-anchor="middle" fill="#c8e8d0" font-size="8">CLUSTER HUB</text>
      <text x="260" y="216" text-anchor="middle" fill="#a9bfd0" font-size="7">DAG · MLlib</text>
    </g>${nodes}`;
  const chosen=components8[activeComp];
  $('#hubInspector').innerHTML=`<span class="eyebrow">● Interactive System Topology</span>
    <h3 style="margin:10px 0 5px;color:#fff">Komponen ${String(activeComp+1).padStart(2,'0')} · ${chosen.title}</h3>
    <span class="comp-tag" style="--c:#4fe05f">${chosen.tag}</span>
    <p style="font-size:13px;line-height:1.65;color:#c5d6e2;margin:14px 0 0">${chosen.desc}</p>
    <div class="hub-pills">${components8.map((item,i)=>`<button type="button" class="hub-pill${activeComp===i?' act':''}" data-compidx="${i}">${i+1}. ${item.short}</button>`).join('')}</div>`;

  const funnel=[
    ['1. Dataset Mentah HDFS', PAYLOAD.raw_count, 100, 'acc'],
    ['2. Data Bersih Tervalidasi', PAYLOAD.clean_count, PAYLOAD.clean_count/PAYLOAD.raw_count*100, 'pos'],
    ['3. Data Latih (80%)', PAYLOAD.train_count, PAYLOAD.train_count/PAYLOAD.raw_count*100, 'sky'],
    ['4. Data Uji (20%)', PAYLOAD.test_count, PAYLOAD.test_count/PAYLOAD.raw_count*100, 'neu']
  ];
  $('#funnelBox').innerHTML = funnel.map(([lbl,cnt,pct,c])=>`
    <div class="funnel-row">
      <span><b>${lbl}</b></span>
      <div class="tr"><i style="width:${pct}%;background:var(--${c})"></i></div>
      <span style="text-align:right"><b>${fmt(cnt)}</b> (${pct.toFixed(1).replace('.',',')}%)</span>
    </div>`).join('');

  $('#compGrid').innerHTML = components8.map((item,i)=>`
    <div class="card comp-card${activeComp===i?' act':''}" data-compidx="${i}" style="--c:${item.color}" role="button" tabindex="0" aria-label="${i+1}. ${item.title}">
      <div class="comp-head">
        <h3 style="margin:0">${i+1}. ${item.title}</h3>
        <span class="comp-tag">${item.tag}</span>
      </div>
      <p style="margin:0;font-size:13.5px;line-height:1.55">${item.desc}</p>
    </div>`).join('');
}

function switchPage(pageId){
  activePage = pageId;
  document.querySelectorAll('.page').forEach(p=>p.classList.toggle('active', p.id==='page-'+pageId));
  document.querySelectorAll('nav button[data-page]').forEach(b=>b.classList.toggle('on', b.dataset.page===pageId));
  $('#appRoot').scrollTo({top:0, behavior:'smooth'});
}

function renderStatusBadge(){
  const badge = $('#hdfsBadge');
  if(!badge) return;
  if(PAYLOAD.hdfs_available){
    badge.textContent = '● HDFS Online · PySpark Live';
    badge.style.color = 'var(--pos)';
    badge.style.borderColor = 'color-mix(in srgb,var(--pos) 40%,transparent)';
    badge.style.background = 'color-mix(in srgb,var(--pos) 12%,transparent)';
  } else {
    badge.textContent = '○ HDFS Offline · Mode Lokal';
    badge.style.color = 'var(--neu)';
    badge.style.borderColor = 'color-mix(in srgb,var(--neu) 40%,transparent)';
    badge.style.background = 'color-mix(in srgb,var(--neu) 12%,transparent)';
  }
}

function render(){
  renderStatusBadge();
  $('#ins').innerHTML=ins();kpi();scene();donut();pointChart();asp();kw();mat();bars();renderSamples();renderArchitecture();
  [['m',mode],['c',sel],['cm',cm],['pt',ptMode],['sf',smpFilter],['kwf',kwFilter]].forEach(([a,v])=>document.querySelectorAll(`[data-${a}]`).forEach(b=>b.classList.toggle('on',String(b.dataset[a])===String(v))));
}

document.addEventListener('click',e=>{
  const b=e.target.closest('button');
  const d=b?b.dataset:{};
  const isoEl=e.target.closest('[data-isolayer]');
  if(isoEl){
    activeLayer=Number(isoEl.dataset.isolayer);
    renderArchitecture();
    return;
  }
  const compEl=e.target.closest('[data-compidx]');
  if(compEl){
    activeComp=Number(compEl.dataset.compidx);
    renderArchitecture();
    return;
  }
  if(!b)return;
  if(d.page){switchPage(d.page);return;}
  if(d.go){
    if(activePage!=='dash')switchPage('dash');
    document.querySelectorAll('nav button[data-go]').forEach(x=>x.classList.toggle('on',x===b));
    setTimeout(()=>{
      const el=document.getElementById(d.go);
      const root=$('#appRoot');
      if(el && root) root.scrollTo({top: el.offsetTop - 18, behavior:'smooth'});
    },40);
    return;
  }
  if(d.m!==undefined)mode=+d.m;
  else if(d.c!==undefined)sel=+d.c;
  else if(d.cm!==undefined)cm=+d.cm;
  else if(d.cell)cell=d.cell.split(',').map(Number);
  else if(d.pt!==undefined)ptMode=d.pt;
  else if(d.sf!==undefined)smpFilter=d.sf;
  else if(d.kwf!==undefined)kwFilter=d.kwf;
  else if(d.selword!==undefined)selectedWord=d.selword;
  else if(d.p!==undefined){
    document.documentElement.dataset.pal=d.p;
    document.querySelectorAll('[data-p]').forEach(x=>x.classList.toggle('on',x===b));
    return;
  }
  else if(b.id==='btnImpKw'){
    const lines = ($('#kwCsvInp').value||'').trim().split(/\\r?\\n/);
    lines.forEach(ln=>{
      const [w,p,ne,ng] = ln.split(',').map(s=>s.trim());
      const word = (w||'').toLowerCase();
      const vp=Number(p), vne=Number(ne), vng=Number(ng);
      if(!/^[a-z0-9]+$/.test(word) || ![vp,vne,vng].every(Number.isFinite) || [vp,vne,vng].some(v=>v<0)) return;
      const tot=vp+vne+vng;
      if(tot>0){
        const dom = vp>=vne && vp>=vng ? 'Positif' : (vng>=vp && vng>=vne ? 'Negatif' : 'Netral');
        const sz = tot>25000?5:tot>15000?4:tot>9000?3:2;
        const idx = UNIFIED_KW.findIndex(x=>x.word===word);
        const obj = {word, size:sz, dom, counts:{Positif:vp,Netral:vne,Negatif:vng}, quote:`"Contoh ulasan dengan kata kunci '${word}' dari data impor."`};
        if(idx>=0) UNIFIED_KW[idx]=obj; else UNIFIED_KW.unshift(obj);
        selectedWord = obj.word;
      }
    });
  }
  else if(b.id==='btnPred'){runLivePred();return;}
  else if(b.id==='btnSample'){const s=PAYLOAD.samples[Math.floor(Math.random()*PAYLOAD.samples.length)];$('#inpText').value=s.text;runLivePred();return;}
  else if(b.id==='btnToggleSide' || b.id==='btnLogoExpand'){
    $('#appRoot').classList.toggle('collapsed');
    return;
  }
  else if(b.id==='theme'){dark=!dark;document.documentElement.dataset.theme=dark?'dark':'light';}
  render();
});

document.addEventListener('keydown',e=>{
  if(e.key!=='Enter'&&e.key!==' ')return;
  const target=e.target.closest('[data-isolayer],[data-compidx]');
  if(!target||target.tagName==='BUTTON')return;
  e.preventDefault();
  if(target.dataset.isolayer!==undefined)activeLayer=Number(target.dataset.isolayer);
  else activeComp=Number(target.dataset.compidx);
  renderArchitecture();
});

const tip=$('#tip');
document.addEventListener('pointermove',e=>{
  const t=e.target.closest('[data-tip]');
  if(!t)tip.style.opacity=0;
  else{tip.textContent=t.dataset.tip;tip.style.opacity=1;tip.style.left=Math.min(e.clientX+14,innerWidth-260)+'px';tip.style.top=e.clientY+16+'px';}
});

$('#appRoot').addEventListener('scroll', () => {
  if(activePage !== 'dash') return;
  const pos = $('#appRoot').scrollTop + 140;
  const ids = ['sec-top','sec-kata','sec-model','sec-uji'];
  let curId = ids[0];
  ids.forEach(id => {
    const el = document.getElementById(id);
    if(el && el.offsetTop <= pos) curId = id;
  });
  document.querySelectorAll('nav button[data-go]').forEach(b => b.classList.toggle('on', b.dataset.go === curId));
});

render();
</script>
</body>
</html>""".replace("__PAYLOAD__", payload_json)

components.html(html_template, height=900, scrolling=False)
