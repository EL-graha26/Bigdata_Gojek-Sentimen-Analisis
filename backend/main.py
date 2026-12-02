from pathlib import Path
from functools import lru_cache
import re
import socket

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pyspark.sql.functions import lit

app = FastAPI(title="Gojek Big Data Sentiment API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_DIR / "output" / "tables"
REQUIRED_TABLES = {
    "distribusi": "ringkasan_distribusi_sentimen.csv",
    "confusion_matrix": "ringkasan_confusion_matrix.csv",
    "evaluasi_kelas": "evaluasi_per_kelas.csv",
    "gridsearch": "hasil_gridsearch_cv.csv",
    "bobot_kata": "bobot_fitur_model.csv",
    "sampel": "sampel_prediksi.csv",
}
MODEL_PATH = (
    "hdfs://localhost:9000/bd_data/gojek_dataset/processed/"
    "best_sentiment_model"
)


class ReviewRequest(BaseModel):
    text: str


@app.get("/api/health")
def get_health():
    try:
        with socket.create_connection(("localhost", 9000), timeout=2):
            hdfs_available = True
    except OSError:
        hdfs_available = False
    return {
        "status": "online",
        "hdfs_available": hdfs_available,
        "tables_available": all(
            (TABLE_DIR / filename).is_file()
            for filename in REQUIRED_TABLES.values()
        ),
    }


@lru_cache(maxsize=1)
def get_spark_session():
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName("FastAPILiveInference")
        .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        .getOrCreate()
    )


@lru_cache(maxsize=1)
def get_inference_model():
    from pyspark.ml import PipelineModel

    spark = get_spark_session()
    model_path = spark._jvm.org.apache.hadoop.fs.Path(MODEL_PATH)
    filesystem = model_path.getFileSystem(spark._jsc.hadoopConfiguration())
    if not filesystem.exists(model_path):
        raise HTTPException(
            status_code=503,
            detail="Model belum tersedia di HDFS. Jalankan pipeline ML terlebih dahulu.",
        )
    return PipelineModel.load(MODEL_PATH)


@app.get("/api/summary")
def get_summary():
    missing = [
        filename
        for filename in REQUIRED_TABLES.values()
        if not (TABLE_DIR / filename).is_file()
    ]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Artefak ringkasan belum tersedia: {', '.join(missing)}",
        )

    tables = {
        key: pd.read_csv(TABLE_DIR / filename)
        for key, filename in REQUIRED_TABLES.items()
    }
    matrix = pd.read_csv(
        TABLE_DIR / REQUIRED_TABLES["confusion_matrix"], index_col=0
    ).fillna(0)
    confusion_rows = [
        {
            "actual": str(actual),
            **{
                str(predicted): int(matrix.loc[actual, predicted])
                for predicted in matrix.columns
            },
        }
        for actual in matrix.index
    ]
    return {
        "kpi": {
            "raw_rows": 448600,
            "clean_rows": 441511,
            "accuracy": 87.29,
            "f1_score": 85.88,
            "best_params": "regParam=0.01, elasticNetParam=0.0 (L2 Ridge)",
        },
        "distribusi": tables["distribusi"].to_dict(orient="records"),
        "confusion_matrix": confusion_rows,
        "evaluasi_kelas": tables["evaluasi_kelas"].to_dict(orient="records"),
        "gridsearch": tables["gridsearch"].to_dict(orient="records"),
        "bobot_kata": tables["bobot_kata"].to_dict(orient="records"),
        "sampel": tables["sampel"].head(100).to_dict(orient="records"),
    }


@app.post("/api/predict")
def predict_sentiment(req: ReviewRequest):
    clean = re.sub(r"[^a-zA-Z\s]", " ", req.text.lower()).strip()
    if not clean:
        raise HTTPException(status_code=422, detail="Teks ulasan tidak boleh kosong.")

    spark = get_spark_session()
    model = get_inference_model()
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
        "sentiment": label_map.get(label_index, "Netral"),
        "probabilities": {
            label: round(float(probabilities[index]) * 100, 2)
            for index, label in enumerate(label_names)
        },
    }
