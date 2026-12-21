
import json
import pytest

from cv_engine.model_comparator import CVModelComparator


@pytest.fixture
def comparator(tmp_path):
    return CVModelComparator(
        output_dir=tmp_path / "comparison"
    )


def sample_models():
    return [
        {
            "name": "MobileNet",
            "metrics": {
                "accuracy": 0.90,
                "precision": 0.89,
                "recall": 0.88,
                "f1_score": 0.885,
            },
            "model_path": "mobilenet.pth",
        },
        {
            "name": "ResNet",
            "metrics": {
                "accuracy": 0.95,
                "precision": 0.94,
                "recall": 0.93,
                "f1_score": 0.935,
            },
            "model_path": "resnet.pth",
        },
    ]


def test_initialization(comparator):
    assert comparator.models == []
    assert comparator.best_model is None
    assert comparator.output_dir.exists()


def test_valid_classification_task():
    assert (
        CVModelComparator._normalize_task("classification")
        == "image_classification"
    )


def test_valid_detection_task():
    assert (
        CVModelComparator._normalize_task("detection")
        == "object_detection"
    )


def test_invalid_task():
    with pytest.raises(ValueError):
        CVModelComparator._normalize_task("segmentation")


def test_add_model(comparator):
    model = comparator.add_model(sample_models()[0])

    assert model["name"] == "MobileNet"
    assert len(comparator.models) == 1


def test_invalid_model():
    with pytest.raises(ValueError):
        CVModelComparator._validate_model("invalid")


def test_missing_model_name():
    with pytest.raises(ValueError):
        CVModelComparator._validate_model({
            "metrics": {"accuracy": 0.9}
        })


def test_missing_metrics():
    with pytest.raises(ValueError):
        CVModelComparator._validate_model({
            "name": "Model A",
            "metrics": {},
        })


def test_non_numeric_metric():
    with pytest.raises(ValueError):
        CVModelComparator._validate_model({
            "name": "Model A",
            "metrics": {"accuracy": "high"},
        })


def test_invalid_metric_range():
    with pytest.raises(ValueError):
        CVModelComparator._validate_model({
            "name": "Model A",
            "metrics": {"accuracy": 1.5},
        })


def test_negative_metric():
    with pytest.raises(ValueError):
        CVModelComparator._validate_model({
            "name": "Model A",
            "metrics": {"accuracy": -0.2},
        })


def test_duplicate_model(comparator):
    comparator.add_model(sample_models()[0])

    with pytest.raises(ValueError):
        comparator.add_model(sample_models()[0])


def test_add_multiple_models(comparator):
    added = comparator.add_models(sample_models())

    assert len(added) == 2
    assert len(comparator.models) == 2


def test_compare_classification(comparator):
    comparator.add_models(sample_models())

    result = comparator.compare("classification")

    assert result["models_compared"] == 2
    assert result["best_model"]["name"] == "ResNet"
    assert result["ranking"][0]["rank"] == 1


def test_compare_detection(comparator):
    comparator.add_models([
        {
            "name": "YOLO11n",
            "metrics": {
                "precision": 0.80,
                "recall": 0.75,
                "mAP50": 0.85,
                "mAP50_95": 0.60,
            },
        },
        {
            "name": "YOLO11s",
            "metrics": {
                "precision": 0.90,
                "recall": 0.85,
                "mAP50": 0.92,
                "mAP50_95": 0.72,
            },
        },
    ])

    result = comparator.compare("detection")

    assert result["best_model"]["name"] == "YOLO11s"


def test_requires_two_models(comparator):
    comparator.add_model(sample_models()[0])

    with pytest.raises(ValueError):
        comparator.compare("classification")


def test_custom_weights(comparator):
    comparator.add_models(sample_models())

    result = comparator.compare(
        "classification",
        custom_weights={
            "accuracy": 5,
            "f1_score": 1,
        },
    )

    assert result["best_model"]["name"] == "ResNet"


def test_invalid_custom_weights(comparator):
    comparator.add_models(sample_models())

    with pytest.raises(ValueError):
        comparator.compare(
            "classification",
            custom_weights={"unknown": 1},
        )


def test_zero_custom_weight(comparator):
    comparator.add_models(sample_models())

    with pytest.raises(ValueError):
        comparator.compare(
            "classification",
            custom_weights={"accuracy": 0},
        )


def test_export_before_comparison(comparator):
    with pytest.raises(ValueError):
        comparator.export_json()


def test_json_export(comparator):
    comparator.add_models(sample_models())
    comparator.compare("classification")

    path = comparator.export_json()

    assert path.exists()

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["best_model"]["name"] == "ResNet"


def test_csv_export(comparator):
    comparator.add_models(sample_models())
    comparator.compare("classification")

    path = comparator.export_csv()

    assert path.exists()


def test_reset(comparator):
    comparator.add_models(sample_models())
    comparator.compare("classification")

    comparator.reset()

    assert comparator.models == []
    assert comparator.best_model is None
    assert comparator.comparison_results == {}


def test_load_evaluation_result(comparator, tmp_path):
    report = tmp_path / "evaluation.json"

    report.write_text(
        json.dumps({
            "task": "image_classification",
            "accuracy": 0.95,
            "precision_weighted": 0.94,
            "recall_weighted": 0.93,
            "f1_weighted": 0.935,
        }),
        encoding="utf-8",
    )

    model = comparator.load_evaluation_result(
        name="TestModel",
        evaluation_path=report,
        model_path="test.pth",
    )

    assert model["name"] == "TestModel"
    assert model["metrics"]["accuracy"] == 0.95


def test_missing_evaluation_report(comparator, tmp_path):
    with pytest.raises(FileNotFoundError):
        comparator.load_evaluation_result(
            "Model",
            tmp_path / "missing.json",
        )
