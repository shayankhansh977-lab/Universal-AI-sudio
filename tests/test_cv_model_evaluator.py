
import json
import pytest
import numpy as np
import json
from pathlib import Path

import pytest
import numpy as np

from cv_engine.model_evaluator import CVModelEvaluator

from cv_engine.model_evaluator import CVModelEvaluator


@pytest.fixture
def evaluator(tmp_path):
    return CVModelEvaluator(
        output_dir=tmp_path / "evaluation"
    )


def test_initialization(evaluator):
    assert evaluator.status == "idle"
    assert evaluator.output_dir.exists()


def test_valid_classification_task():
    assert (
        CVModelEvaluator._validate_task("classification")
        == "image_classification"
    )


def test_valid_detection_task():
    assert (
        CVModelEvaluator._validate_task("detection")
        == "object_detection"
    )


def test_invalid_task():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_task("segmentation")


def test_valid_labels_and_predictions():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])

    actual_true, actual_pred = (
        CVModelEvaluator._validate_labels_and_predictions(
            y_true,
            y_pred,
        )
    )

    assert len(actual_true) == 4
    assert len(actual_pred) == 4


def test_empty_labels():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_labels_and_predictions(
            [],
            [],
        )


def test_different_lengths():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_labels_and_predictions(
            [0, 1],
            [0],
        )


def test_two_dimensional_labels():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_labels_and_predictions(
            [[0], [1]],
            [[0], [1]],
        )


def test_negative_class_ids():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_labels_and_predictions(
            [-1, 1],
            [0, 1],
        )


def test_non_integer_labels():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_labels_and_predictions(
            [0.1, 1.2],
            [0, 1],
        )


def test_valid_class_names():
    result = CVModelEvaluator._validate_class_names(
        ["cat", "dog"],
        np.array([0, 1]),
        np.array([1, 0]),
    )

    assert result == ["cat", "dog"]


def test_missing_class_names_are_generated():
    result = CVModelEvaluator._validate_class_names(
        None,
        np.array([0, 1]),
        np.array([1, 0]),
    )

    assert result == ["0", "1"]


def test_insufficient_class_names():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_class_names(
            ["cat"],
            np.array([0, 1]),
            np.array([1, 0]),
        )


def test_invalid_class_names():
    with pytest.raises(ValueError):
        CVModelEvaluator._validate_class_names(
            ["cat", ""],
            np.array([0, 1]),
            np.array([1, 0]),
        )


def test_classification_evaluation(evaluator):
    pytest.importorskip("sklearn")

    results = evaluator.evaluate_classification(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 1, 1],
        class_names=["cat", "dog"],
    )

    assert results["status"] == "completed"
    assert results["accuracy"] == 0.75
    assert results["samples"] == 4
    assert len(results["confusion_matrix"]) == 2


def test_per_class_metrics(evaluator):
    pytest.importorskip("sklearn")

    results = evaluator.evaluate_classification(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 1, 1],
        class_names=["cat", "dog"],
        save_report=False,
    )

    assert "cat" in results["per_class_metrics"]
    assert "dog" in results["per_class_metrics"]


def test_classification_report_export(evaluator):
    pytest.importorskip("sklearn")

    results = evaluator.evaluate_classification(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 1],
    )

    assert Path(results["report_path"]).exists()


def test_save_report(evaluator):
    path = evaluator.save_report(
        {"accuracy": 0.95},
        "custom_report.json",
    )

    assert path.exists()

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["accuracy"] == 0.95


def test_empty_report(evaluator):
    with pytest.raises(ValueError):
        evaluator.save_report({})


def test_invalid_report_filename(evaluator):
    with pytest.raises(ValueError):
        evaluator.save_report(
            {"accuracy": 0.9},
            "../report.json",
        )


def test_invalid_report_extension(evaluator):
    with pytest.raises(ValueError):
        evaluator.save_report(
            {"accuracy": 0.9},
            "report.csv",
        )


def test_detection_missing_model(evaluator, tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluator.evaluate_detection(
            model_path=tmp_path / "missing.pt",
            data_yaml=tmp_path / "dataset.yaml",
        )


def test_detection_missing_yaml(evaluator, tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"test")

    with pytest.raises(FileNotFoundError):
        evaluator.evaluate_detection(
            model_path=model,
            data_yaml=tmp_path / "missing.yaml",
        )


def test_invalid_detection_image_size(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_detection(
            model_path="model.pt",
            data_yaml="dataset.yaml",
            image_size=0,
        )


def test_invalid_detection_device(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_detection(
            model_path="model.pt",
            data_yaml="dataset.yaml",
            device="unknown",
        )


def test_extract_metric():
    result = CVModelEvaluator._extract_metric(
        {"metrics/mAP50(B)": 0.85},
        ["metrics/mAP50(B)", "metrics/mAP50"],
    )

    assert result == 0.85


def test_extract_missing_metric():
    result = CVModelEvaluator._extract_metric(
        {},
        ["metrics/mAP50(B)"],
    )

    assert result is None


def test_evaluate_classification_entrypoint(evaluator):
    pytest.importorskip("sklearn")

    results = evaluator.evaluate(
        task="classification",
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 1],
    )

    assert results["accuracy"] == 1.0
