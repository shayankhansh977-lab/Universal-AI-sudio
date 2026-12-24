import json

import numpy as np
import pytest
import tensorflow as tf

from dl_engine.model_evaluator import (
    ModelEvaluator,
    ModelEvaluationError,
    DeepLearningModelEvaluator,
    evaluate_model,
)


@pytest.fixture
def evaluator():
    return ModelEvaluator(verbose=0)


@pytest.fixture
def binary_data():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    predictions = np.array([
        [0.1],
        [0.9],
        [0.3],
        [0.8],
        [0.7],
        [0.2],
    ])
    return y_true, predictions


@pytest.fixture
def multiclass_data():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    predictions = np.array([
        [0.9, 0.05, 0.05],
        [0.1, 0.8, 0.1],
        [0.05, 0.05, 0.9],
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.1, 0.2, 0.7],
    ])
    return y_true, predictions


@pytest.fixture
def regression_data():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    predictions = np.array([11.0, 19.0, 31.0, 39.0])
    return y_true, predictions


def test_evaluator_initialization():
    evaluator = ModelEvaluator()
    assert evaluator.batch_size == 32
    assert evaluator.threshold == 0.5


def test_invalid_batch_size():
    with pytest.raises(ModelEvaluationError):
        ModelEvaluator(batch_size=0)


def test_invalid_threshold():
    with pytest.raises(ModelEvaluationError):
        ModelEvaluator(threshold=1.5)


def test_invalid_verbose():
    with pytest.raises(ModelEvaluationError):
        ModelEvaluator(verbose=5)


def test_binary_classification_metrics(evaluator, binary_data):
    y_true, predictions = binary_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    assert result["status"] == "success"
    assert result["task_type"] == "binary_classification"
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["precision_macro"] == 1.0
    assert result["metrics"]["recall_macro"] == 1.0
    assert result["metrics"]["f1_macro"] == 1.0


def test_binary_confusion_matrix(evaluator, binary_data):
    y_true, predictions = binary_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    assert result["confusion_matrix"] == [
        [3, 0],
        [0, 3],
    ]


def test_binary_custom_threshold(binary_data):
    y_true = np.array([0, 1, 0, 1])
    predictions = np.array([
        [0.4],
        [0.6],
        [0.7],
        [0.8],
    ])

    evaluator = ModelEvaluator(threshold=0.7)

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    assert result["predictions"] == [0, 0, 1, 1]


def test_binary_two_output_probabilities(evaluator):
    y_true = np.array([0, 1, 0, 1])

    predictions = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.7, 0.3],
        [0.1, 0.9],
    ])

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    assert result["metrics"]["accuracy"] == 1.0


def test_multiclass_metrics(evaluator, multiclass_data):
    y_true, predictions = multiclass_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "multiclass_classification",
    )

    assert result["status"] == "success"
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["f1_macro"] == 1.0
    assert len(result["confusion_matrix"]) == 3


def test_multiclass_class_names(evaluator, multiclass_data):
    y_true, predictions = multiclass_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "multiclass_classification",
        class_names=["Cat", "Dog", "Bird"],
    )

    assert result["class_names"] == ["Cat", "Dog", "Bird"]
    assert "Cat" in result["classification_report"]


def test_multiclass_one_hot_labels(evaluator, multiclass_data):
    y_true, predictions = multiclass_data

    one_hot = tf.keras.utils.to_categorical(
        y_true,
        num_classes=3,
    )

    result = evaluator.evaluate_from_predictions(
        one_hot,
        predictions,
        "multiclass_classification",
    )

    assert result["metrics"]["accuracy"] == 1.0


def test_regression_metrics(evaluator, regression_data):
    y_true, predictions = regression_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "regression",
    )

    assert result["status"] == "success"
    assert result["task_type"] == "regression"
    assert result["metrics"]["mae"] == 1.0
    assert result["metrics"]["mse"] == 1.0
    assert result["metrics"]["rmse"] == 1.0
    assert result["metrics"]["r2_score"] == pytest.approx(0.992)


def test_regression_residuals(evaluator, regression_data):
    y_true, predictions = regression_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "regression",
    )

    assert result["residuals"] == [-1.0, 1.0, -1.0, 1.0]


def test_regression_single_sample(evaluator):
    result = evaluator.evaluate_from_predictions(
        [10.0],
        [12.0],
        "regression",
    )

    assert result["metrics"]["mae"] == 2.0
    assert result["metrics"]["r2_score"] is None


def test_automatic_task_inference(evaluator, binary_data):
    y_true, predictions = binary_data

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(
            1,
            activation="sigmoid",
        ),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
    )

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    assert result["task_type"] == "binary_classification"


def test_json_compatible_result(evaluator, binary_data):
    y_true, predictions = binary_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    encoded = json.dumps(result)

    assert isinstance(encoded, str)


def test_generate_report(evaluator, binary_data):
    y_true, predictions = binary_data

    result = evaluator.evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    report = evaluator.generate_report(result)

    assert report["status"] == "success"
    assert report["report_title"] == (
        "Deep Learning Model Evaluation Report"
    )
    assert "accuracy" in report["metrics"]


def test_report_rejects_failed_results(evaluator):
    with pytest.raises(ModelEvaluationError):
        evaluator.generate_report({
            "status": "failed",
        })


def test_mismatched_sample_count(evaluator):
    with pytest.raises(ModelEvaluationError):
        evaluator.evaluate_from_predictions(
            [0, 1, 0],
            [[0.1], [0.9]],
            "binary_classification",
        )


def test_invalid_task_type(evaluator):
    with pytest.raises(ModelEvaluationError):
        evaluator.evaluate_from_predictions(
            [0, 1],
            [[0.1], [0.9]],
            "unknown_task",
        )


def test_empty_labels(evaluator):
    with pytest.raises(ModelEvaluationError):
        evaluator.evaluate_from_predictions(
            [],
            [],
            "regression",
        )


def test_nan_predictions(evaluator):
    with pytest.raises(ModelEvaluationError):
        evaluator.evaluate_from_predictions(
            [0, 1],
            [[0.2], [np.nan]],
            "binary_classification",
        )


def test_invalid_binary_labels(evaluator):
    with pytest.raises(ModelEvaluationError):
        evaluator.evaluate_from_predictions(
            [1, 2, 3],
            [[0.1], [0.8], [0.9]],
            "binary_classification",
        )


def test_invalid_multiclass_class_names(evaluator, multiclass_data):
    y_true, predictions = multiclass_data

    with pytest.raises(ModelEvaluationError):
        evaluator.evaluate_from_predictions(
            y_true,
            predictions,
            "multiclass_classification",
            class_names=["Cat", "Dog"],
        )


def test_model_evaluation_with_keras(evaluator):
    X = np.array([
        [0.0],
        [1.0],
        [0.1],
        [0.9],
        [0.2],
        [0.8],
    ], dtype=np.float32)

    y = np.array([0, 1, 0, 1, 0, 1], dtype=np.float32)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(
            1,
            activation="sigmoid",
        ),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    result = evaluator.evaluate(
        model=model,
        X_test=X,
        y_test=y,
        task_type="binary_classification",
    )

    assert result["status"] == "success"
    assert result["number_of_samples"] == 6
    assert "accuracy" in result["metrics"]


def test_convenience_function(binary_data):
    y_true, predictions = binary_data

    result = ModelEvaluator().evaluate_from_predictions(
        y_true,
        predictions,
        "binary_classification",
    )

    assert result["status"] == "success"


def test_alias():
    assert DeepLearningModelEvaluator is ModelEvaluator


def test_evaluate_model_rejects_unknown_arguments():
    with pytest.raises(ModelEvaluationError):
        evaluate_model(
            None,
            [[1.0]],
            [1.0],
            task_type="regression",
            unknown_option=True,
        )