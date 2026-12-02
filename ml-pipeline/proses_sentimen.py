from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import HashingTF, IDF, StopWordsRemover, StringIndexer, Tokenizer
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    desc,
    explode,
    length,
    lower,
    regexp_replace,
    split,
    trim,
    when,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT_DIR / "output" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

HDFS_RAW_PATH = (
    "hdfs://localhost:9000/bd_data/gojek_dataset/raw/reviews_gojek_raw.parquet"
)
HDFS_PROCESSED_PATH = "hdfs://localhost:9000/bd_data/gojek_dataset/processed"
HDFS_MODEL_PATH = f"{HDFS_PROCESSED_PATH}/best_sentiment_model"
HDFS_PREDICTIONS_PATH = f"{HDFS_PROCESSED_PATH}/hasil_prediksi.parquet"

spark = (
    SparkSession.builder.appName("GojekSentimentAnalysis_Hadoop")
    .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

df_spark = spark.read.parquet(HDFS_RAW_PATH)
raw_rows = df_spark.count()
print(f"baris terbaca dari hdfs: {raw_rows}")

df_clean = (
    df_spark.dropna(subset=["content", "score"])
    .dropDuplicates(["content", "at"])
    .withColumn(
        "clean_text",
        trim(regexp_replace(lower(col("content")), "[^a-zA-Z\\s]", " ")),
    )
    .filter(col("clean_text") != "")
)

clean_rows = df_clean.count()
print(f"baris bersih siap diproses: {clean_rows}")

df_labeled = (
    df_clean.withColumn(
        "label",
        when(col("score").isin(1, 2), "Negatif")
        .when(col("score") == 3, "Netral")
        .when(col("score").isin(4, 5), "Positif"),
    )
    .dropna(subset=["label"])
)
s_df = df_labeled.select(col("label"), col("clean_text").alias("text"))

stopwords_id = [
    "yang", "untuk", "pada", "ke", "para", "namun", "menurut", "antara", "dia",
    "dua", "ia", "seperti", "jika", "sehingga", "kembali", "dan", "ini", "itu",
    "di", "dari", "dengan", "adalah", "ada", "akan", "atau", "juga", "sudah",
    "saya", "aku", "kamu", "anda", "nya", "yg", "dg", "ga", "gak", "nggak",
    "aja", "saja", "bisa", "lagi", "kalau", "kalo", "sama", "jadi", "apa", "ya",
]

label_indexer = StringIndexer(inputCol="label", outputCol="label_index")
tokenizer = Tokenizer(inputCol="text", outputCol="words")
remover = StopWordsRemover(
    inputCol="words", outputCol="filtered_words", stopWords=stopwords_id
)
hashing_tf = HashingTF(
    inputCol="filtered_words", outputCol="rawFeatures", numFeatures=10000
)
idf = IDF(inputCol="rawFeatures", outputCol="features")
preprocessing = Pipeline(
    stages=[label_indexer, tokenizer, remover, hashing_tf, idf]
)
prep_model = preprocessing.fit(s_df)
prepared_df = prep_model.transform(s_df)
label_labels = prep_model.stages[0].labels

train_data, test_data = prepared_df.randomSplit([0.8, 0.2], seed=0)
train_data.cache()
test_data.cache()

lr = LogisticRegression(
    maxIter=10, featuresCol="features", labelCol="label_index"
)
param_grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam, [0.01, 0.1, 1.0])
    .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0])
    .build()
)
evaluator = MulticlassClassificationEvaluator(
    labelCol="label_index",
    predictionCol="prediction",
    metricName="accuracy",
)
crossval = CrossValidator(
    estimator=lr,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=3,
    seed=0,
)

print("\nmelatih model dengan grid search dan 3-fold cross-validation...")
cv_model = crossval.fit(train_data)
best_lr = cv_model.bestModel
best_reg_param = float(best_lr._java_obj.getRegParam())
best_elastic_net_param = float(best_lr._java_obj.getElasticNetParam())
print(f"parameter reg terbaik: {best_reg_param}")
print(f"parameter elastic net terbaik: {best_elastic_net_param}")

grid_rows = []
for param_map, accuracy in zip(param_grid, cv_model.avgMetrics):
    grid_rows.append(
        {
            "regParam": float(param_map[lr.regParam]),
            "elasticNetParam": float(param_map[lr.elasticNetParam]),
            "accuracy": float(accuracy),
        }
    )
grid_table = pd.DataFrame(grid_rows).sort_values("accuracy", ascending=False)
grid_table.insert(0, "rank", range(1, len(grid_table) + 1))
grid_table.to_csv(TABLE_DIR / "hasil_gridsearch_cv.csv", index=False)

predictions = cv_model.transform(test_data)
overall_metrics = {
    "accuracy": evaluator.evaluate(
        predictions, {evaluator.metricName: "accuracy"}
    ),
    "weighted_precision": evaluator.evaluate(
        predictions, {evaluator.metricName: "weightedPrecision"}
    ),
    "weighted_recall": evaluator.evaluate(
        predictions, {evaluator.metricName: "weightedRecall"}
    ),
    "f1_score": evaluator.evaluate(predictions, {evaluator.metricName: "f1"}),
}
print("\nhasil evaluasi:")
for metric, value in overall_metrics.items():
    print(f"{metric}: {value:.4f}")

class_metrics = []
for index, name in enumerate(label_labels):
    label_index = float(index)
    class_metrics.append(
        {
            "Sentimen": name,
            "Precision": evaluator.evaluate(
                predictions,
                {
                    evaluator.metricName: "precisionByLabel",
                    evaluator.metricLabel: label_index,
                },
            ),
            "Recall": evaluator.evaluate(
                predictions,
                {
                    evaluator.metricName: "recallByLabel",
                    evaluator.metricLabel: label_index,
                },
            ),
            "F1-Score": evaluator.evaluate(
                predictions,
                {
                    evaluator.metricName: "fMeasureByLabel",
                    evaluator.metricLabel: label_index,
                },
            ),
        }
    )
pd.DataFrame(class_metrics).to_csv(
    TABLE_DIR / "evaluasi_per_kelas.csv", index=False
)

predicted_label = (
    when(col("prediction") == 0.0, label_labels[0])
    .when(col("prediction") == 1.0, label_labels[1])
    .when(col("prediction") == 2.0, label_labels[2])
    .otherwise("Tidak diketahui")
)
predictions_named = predictions.withColumn("pred_label", predicted_label)

actual_counts = (
    predictions_named.groupBy("label")
    .count()
    .toPandas()
    .set_index("label")["count"]
)
predicted_counts = (
    predictions_named.groupBy("pred_label")
    .count()
    .toPandas()
    .set_index("pred_label")["count"]
)
class_order = ["Positif", "Netral", "Negatif"]
distribution = pd.DataFrame(
    {
        "Sentimen": class_order,
        "Aktual (Data Uji)": [int(actual_counts.get(name, 0)) for name in class_order],
        "Prediksi Model": [
            int(predicted_counts.get(name, 0)) for name in class_order
        ],
    }
)
distribution.to_csv(
    TABLE_DIR / "ringkasan_distribusi_sentimen.csv", index=False
)

confusion_rows = (
    predictions_named.groupBy("label", "pred_label").count().toPandas()
)
confusion_matrix = pd.DataFrame(0, index=class_order, columns=class_order)
for _, row in confusion_rows.iterrows():
    if row["label"] in class_order and row["pred_label"] in class_order:
        confusion_matrix.loc[row["label"], row["pred_label"]] = int(row["count"])
confusion_matrix.to_csv(TABLE_DIR / "ringkasan_confusion_matrix.csv")

sample_predictions = (
    predictions_named.select(
        col("label").alias("actual_label"),
        "text",
        "pred_label",
        (col("label") == col("pred_label")).alias("is_correct"),
    )
    .limit(1000)
    .toPandas()
)
sample_predictions.to_csv(TABLE_DIR / "sampel_prediksi.csv", index=False)

print("\nmenyusun bobot kata...")
word_counts = (
    s_df.select(explode(split(col("text"), "\\s+")).alias("word"))
    .filter((length(col("word")) > 2) & (~col("word").isin(stopwords_id)))
    .groupBy("word")
    .count()
    .orderBy(desc("count"))
    .limit(10000)
    .collect()
)
coefficient_matrix = best_lr.coefficientMatrix.toArray()
feature_weights = []
for class_index, sentiment in enumerate(label_labels):
    weights = [
        {
            "sentiment": sentiment,
            "word": row["word"],
            "coefficient": float(
                coefficient_matrix[class_index][hashing_tf.indexOf(row["word"])]
            ),
        }
        for row in word_counts
    ]
    feature_weights.extend(
        sorted(weights, key=lambda item: item["coefficient"], reverse=True)[:100]
    )
pd.DataFrame(feature_weights).to_csv(
    TABLE_DIR / "bobot_fitur_model.csv", index=False
)

inference_model = PipelineModel(stages=prep_model.stages + [best_lr])
inference_model.write().overwrite().save(HDFS_MODEL_PATH)
predictions_named.select("label", "text", "prediction", "pred_label").write.mode(
    "overwrite"
).parquet(HDFS_PREDICTIONS_PATH)

print(f"\nmodel dan hasil prediksi tersimpan di {HDFS_PROCESSED_PATH}")
print(f"tabel evaluasi tersimpan di {TABLE_DIR}")

train_data.unpersist()
test_data.unpersist()
spark.stop()
