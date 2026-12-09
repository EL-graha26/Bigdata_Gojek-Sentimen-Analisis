"""Tahap Split Data, Class Weighting, NGram(2)+TF-IDF, dan Tuning Logistic Regression."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import HashingTF, IDF, NGram, SQLTransformer, StringIndexer
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame
from pyspark.sql.functions import broadcast, col, lit

from src.config import CLASS_ORDER


def split_train_test(
    df_clean: DataFrame,
    train_ratio: float = 0.8,
    test_ratio: float = 0.2,
    seed: int = 0,
) -> Tuple[DataFrame, DataFrame, int, int]:
    """Memisahkan data bersih 80% Train / 20% Test (seed=0) sebelum hitung bobot & IDF."""
    train_df, test_df = df_clean.randomSplit([train_ratio, test_ratio], seed=seed)
    train_df.cache()
    test_df.cache()
    train_count = train_df.count()
    test_count = test_df.count()
    print(f"[DEBUG][Split] Train: {train_count} baris | Test: {test_count} baris (seed={seed})")
    return train_df, test_df, train_count, test_count


def compute_class_weights(
    train_df: DataFrame,
    test_df: DataFrame,
) -> Tuple[DataFrame, DataFrame]:
    """Menghitung bobot penyeimbang kelas (`classWeight`) hanya dari data Training.

    Formula seimbang: total_train / (jumlah_kelas * jumlah_sampel_kelas).
    """
    counts_df = train_df.groupBy("label").count()
    total_train = train_df.count()
    num_classes = max(counts_df.count(), len(CLASS_ORDER))

    weights_df = counts_df.withColumn(
        "classWeight",
        lit(float(total_train)) / (lit(float(num_classes)) * col("count").cast("double")),
    ).select("label", "classWeight")

    print("[DEBUG][ClassWeight] Bobot penyeimbang kelas dari data Training:")
    for row in weights_df.collect():
        print(f"  - {row['label']}: {row['classWeight']:.4f}")

    train_weighted = train_df.join(broadcast(weights_df), on="label", how="left").fillna({"classWeight": 1.0})
    test_weighted = test_df.join(broadcast(weights_df), on="label", how="left").fillna({"classWeight": 1.0})
    return train_weighted, test_weighted


def train_sentiment_model(
    train_df: DataFrame,
    test_df: DataFrame,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Melatih NGram(2) + HashingTF + IDF + Multinomial LogisticRegression (3-Fold CV)."""
    seed = int(config["random_seed"])
    ngram_n = int(config.get("ngram_n", 2))
    num_features = int(config["num_features"])
    max_iter = int(config["max_iter"])
    cv_folds = int(config["cv_folds"])
    reg_params: List[float] = [float(x) for x in config["reg_params"]]

    # Tahap fitur dilakukan sekali sebelum CrossValidator agar 3-Fold CV berjalan jauh lebih cepat
    label_indexer = StringIndexer(
        inputCol="label", outputCol="label_index", handleInvalid="keep"
    )
    ngram = NGram(n=ngram_n, inputCol="filtered_words", outputCol="bigrams")
    combine_tokens = SQLTransformer(
        statement="SELECT *, concat(filtered_words, bigrams) AS combined_tokens FROM __THIS__"
    )
    hashing_tf = HashingTF(
        inputCol="combined_tokens",
        outputCol="rawFeatures",
        numFeatures=num_features,
    )
    idf = IDF(inputCol="rawFeatures", outputCol="features")

    feature_pipeline = Pipeline(
        stages=[label_indexer, ngram, combine_tokens, hashing_tf, idf]
    )
    feature_model = feature_pipeline.fit(train_df)

    train_prepared = feature_model.transform(train_df).cache()
    test_prepared = feature_model.transform(test_df).cache()
    label_labels = list(feature_model.stages[0].labels)

    # Multinomial Logistic Regression dengan bobot kelas & regularisasi L2 murni (elasticNetParam=0.0)
    # Menggunakan L-BFGS (bukan OWLQN) agar stabil dan bebas StepSizeUnderflow pada TF-IDF berdimensi tinggi
    lr = LogisticRegression(
        maxIter=max_iter,
        elasticNetParam=0.0,
        featuresCol="features",
        labelCol="label_index",
        weightCol="classWeight",
        family="multinomial",
    )
    param_grid = ParamGridBuilder().addGrid(lr.regParam, reg_params).build()

    # [SENTUHAN MANUAL] Anda dapat mengubah metricName menjadi "accuracy" jika ingin memilih
    # model terbaik berdasarkan akurasi mentah, bukan Weighted F1.
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label_index",
        predictionCol="prediction",
        metricName="f1",
    )
    crossval = CrossValidator(
        estimator=lr,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=cv_folds,
        seed=seed,
    )

    print(f"[DEBUG][Modeling] Menjalankan {cv_folds}-Fold CV pada {len(param_grid)} kombinasi regParam...")
    cv_model = crossval.fit(train_prepared)
    best_lr = cv_model.bestModel
    best_reg_param = float(best_lr._java_obj.getRegParam())
    best_cv_score = float(max(cv_model.avgMetrics))

    print(
        f"[DEBUG][Modeling] Parameter terbaik: regParam={best_reg_param}, "
        f"CV F1={best_cv_score:.4f}"
    )

    predictions = cv_model.transform(test_prepared)
    inference_model = PipelineModel(stages=feature_model.stages + [best_lr])

    train_prepared.unpersist()
    test_prepared.unpersist()

    return {
        "inference_model": inference_model,
        "best_lr": best_lr,
        "label_labels": label_labels,
        "predictions": predictions,
        "evaluator": evaluator,
        "best_reg_param": best_reg_param,
        "best_cv_score": best_cv_score,
    }
