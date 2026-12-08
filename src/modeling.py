"""Tahap rekayasa fitur TF-IDF dan pelatihan Logistic Regression dengan GridSearch CV."""

from __future__ import annotations

from typing import Any, Dict, List

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    HashingTF,
    IDF,
    StopWordsRemover,
    StringIndexer,
    Tokenizer,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame

from src.config import STOPWORDS_ID


def train_sentiment_model(
    train_df: DataFrame,
    test_df: DataFrame,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Melatih Pipeline TF-IDF + Logistic Regression dengan CrossValidator pada train_df.

    Args:
        train_df: DataFrame latih berisi kolom 'label' dan 'text'.
        test_df: DataFrame uji berisi kolom 'label' dan 'text'.
        config: Kamus konfigurasi hyperparameter dan seed.

    Returns:
        Kamus berisi model terbaik, prediksi pada data uji, tabel grid search,
        dan daftar label dari StringIndexer.
    """
    seed = int(config["random_seed"])
    num_features = int(config["num_features"])
    max_iter = int(config["max_iter"])
    cv_folds = int(config["cv_folds"])
    reg_params: List[float] = [float(x) for x in config["reg_params"]]
    enet_params: List[float] = [float(x) for x in config["elastic_net_params"]]

    label_indexer = StringIndexer(
        inputCol="label", outputCol="label_index", handleInvalid="keep"
    )
    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    remover = StopWordsRemover(
        inputCol="words", outputCol="filtered_words", stopWords=STOPWORDS_ID
    )
    hashing_tf = HashingTF(
        inputCol="filtered_words",
        outputCol="rawFeatures",
        numFeatures=num_features,
    )
    idf = IDF(inputCol="rawFeatures", outputCol="features")

    preprocessing_pipeline = Pipeline(
        stages=[label_indexer, tokenizer, remover, hashing_tf, idf]
    )
    prep_model = preprocessing_pipeline.fit(train_df)

    train_prepared = prep_model.transform(train_df).cache()
    test_prepared = prep_model.transform(test_df).cache()
    label_labels = prep_model.stages[0].labels

    lr = LogisticRegression(
        maxIter=max_iter, featuresCol="features", labelCol="label_index"
    )
    param_grid = (
        ParamGridBuilder()
        .addGrid(lr.regParam, reg_params)
        .addGrid(lr.elasticNetParam, enet_params)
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
        numFolds=cv_folds,
        seed=seed,
    )

    cv_model = crossval.fit(train_prepared)
    best_lr = cv_model.bestModel
    best_reg_param = float(best_lr._java_obj.getRegParam())
    best_elastic_net_param = float(best_lr._java_obj.getElasticNetParam())

    grid_rows = [
        {
            "regParam": float(param_map[lr.regParam]),
            "elasticNetParam": float(param_map[lr.elasticNetParam]),
            "accuracy": float(accuracy),
        }
        for param_map, accuracy in zip(param_grid, cv_model.avgMetrics)
    ]

    predictions = cv_model.transform(test_prepared)
    inference_model = PipelineModel(stages=prep_model.stages + [best_lr])

    train_prepared.unpersist()
    test_prepared.unpersist()

    return {
        "inference_model": inference_model,
        "best_lr": best_lr,
        "hashing_tf": hashing_tf,
        "label_labels": label_labels,
        "predictions": predictions,
        "evaluator": evaluator,
        "grid_rows": grid_rows,
        "best_reg_param": best_reg_param,
        "best_elastic_net_param": best_elastic_net_param,
    }
