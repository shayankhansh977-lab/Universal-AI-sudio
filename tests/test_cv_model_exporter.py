import json
from pathlib import Path

import pytest

from cv_engine.model_exporter import CVModelExporter


@pytest.fixture
def exporter(tmp_path):
    return CVModelExporter(output_dir=tmp_path / "exports")


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "best_model.pt"
    path.write_bytes(b"fake-trained-model-weights")
    return path


def test_export_model_success(exporter, model_file):
    result = exporter.export_model(
        model_path=model_file,
        model_name="test_detector",
        task="object_detection",
        framework="ultralytics",
        metrics={"mAP50": 0.91},
        class_names=["person", "car"],
    )

    assert result["success"] is True
    assert Path(result["model_path"]).exists()
    assert Path(result["metadata_path"]).exists()


def test_export_creates_metadata(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "classifier",
        "classification",
        metrics={"accuracy": 0.95},
        class_names=["cat", "dog"],
    )

    with open(result["metadata_path"], encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["model_name"] == "classifier"
    assert metadata["task"] == "classification"
    assert metadata["metrics"]["accuracy"] == 0.95
    assert metadata["class_names"] == ["cat", "dog"]


def test_export_model_checksum(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "checksum_model",
        "classification",
    )

    assert result["checksum"]
    assert len(result["checksum"]) == 64


def test_verify_valid_export(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "valid_model",
        "classification",
    )

    verification = exporter.verify_export(result["export_dir"])

    assert verification["valid"] is True
    assert verification["errors"] == []
    assert verification["checksum_verified"] is True


def test_verify_missing_directory(exporter, tmp_path):
    result = exporter.verify_export(tmp_path / "missing")

    assert result["valid"] is False


def test_verify_missing_metadata(exporter, tmp_path):
    export_dir = tmp_path / "empty_export"
    export_dir.mkdir()

    result = exporter.verify_export(export_dir)

    assert result["valid"] is False
    assert "model_metadata.json is missing." in result["errors"]


def test_verify_missing_model_file(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "missing_model",
        "classification",
    )

    Path(result["model_path"]).unlink()

    verification = exporter.verify_export(result["export_dir"])

    assert verification["valid"] is False
    assert "Exported model artifact is missing." in verification["errors"]


def test_verify_checksum_tampering(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "tampered_model",
        "classification",
    )

    Path(result["model_path"]).write_bytes(b"changed-model-content")

    verification = exporter.verify_export(result["export_dir"])

    assert verification["valid"] is False
    assert "Model artifact size does not match metadata." in verification["errors"]


def test_load_metadata(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "metadata_model",
        "classification",
    )

    metadata = exporter.load_metadata(result["export_dir"])

    assert metadata["model_name"] == "metadata_model"


def test_load_metadata_missing_file(exporter, tmp_path):
    with pytest.raises(FileNotFoundError):
        exporter.load_metadata(tmp_path / "missing")


def test_export_missing_model(exporter, tmp_path):
    with pytest.raises(FileNotFoundError):
        exporter.export_model(
            tmp_path / "missing.pt",
            "model",
            "classification",
        )


def test_export_invalid_task(exporter, model_file):
    with pytest.raises(ValueError):
        exporter.export_model(
            model_file,
            "model",
            "unknown_task",
        )


def test_export_invalid_name(exporter, model_file):
    with pytest.raises(ValueError):
        exporter.export_model(
            model_file,
            "",
            "classification",
        )


def test_export_task_alias(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "alias_model",
        "detection",
    )

    assert result["task"] == "object_detection"


def test_export_best_model(exporter, model_file):
    training_result = {
        "best_model_path": str(model_file),
        "metrics": {"accuracy": 0.92},
        "model_config": {"image_size": 224},
    }

    result = exporter.export_best_model(
        training_result=training_result,
        model_name="best_classifier",
        task="classification",
    )

    assert result["success"] is True

    metadata = exporter.load_metadata(result["export_dir"])

    assert metadata["metrics"]["accuracy"] == 0.92
    assert metadata["model_config"]["image_size"] == 224


def test_export_best_model_missing_checkpoint(exporter):
    with pytest.raises(ValueError):
        exporter.export_best_model(
            training_result={},
            model_name="model",
            task="classification",
        )


def test_directory_model_export(exporter, tmp_path):
    source_dir = tmp_path / "model_folder"
    source_dir.mkdir()
    (source_dir / "weights.bin").write_bytes(b"weights")
    (source_dir / "config.json").write_text('{"size": 224}')

    result = exporter.export_model(
        source_dir,
        "directory_model",
        "classification",
    )

    assert Path(result["model_path"]).is_dir()
    assert (Path(result["model_path"]) / "weights.bin").exists()

    verification = exporter.verify_export(result["export_dir"])

    assert verification["valid"] is True


def test_export_summary(exporter, model_file):
    exporter.export_model(
        model_file,
        "summary_model",
        "classification",
    )

    summary = exporter.get_export_summary()

    assert summary["total_exports"] == 1
    assert summary["valid_exports"] == 1
    assert summary["invalid_exports"] == 0


def test_json_safe_numpy_values(exporter, model_file):
    import numpy as np

    result = exporter.export_model(
        model_file,
        "numpy_model",
        "classification",
        metrics={
            "accuracy": np.float32(0.95),
            "samples": np.int64(100),
        },
    )

    metadata = exporter.load_metadata(result["export_dir"])

    assert metadata["metrics"]["accuracy"] == pytest.approx(0.95)
    assert metadata["metrics"]["samples"] == 100


def test_export_without_checksum(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "no_checksum_model",
        "classification",
        include_checksum=False,
    )

    metadata = exporter.load_metadata(result["export_dir"])

    assert metadata["sha256"] is None

    verification = exporter.verify_export(result["export_dir"])

    assert verification["valid"] is True
    assert verification["checksum_verified"] is False


def test_metadata_path_verification(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "metadata_path_model",
        "classification",
    )

    verification = exporter.verify_export(result["metadata_path"])

    assert verification["valid"] is True


def test_prevent_external_model_path(exporter, model_file):
    result = exporter.export_model(
        model_file,
        "safe_model",
        "classification",
    )

    metadata_path = Path(result["metadata_path"])

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    metadata["model_file"] = "../../outside.pt"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file)

    verification = exporter.verify_export(result["export_dir"])

    assert verification["valid"] is False
    assert "Model path points outside the export directory." in verification["errors"]


def test_export_numpy_config(exporter, model_file):
    import numpy as np

    result = exporter.export_model(
        model_file,
        "config_model",
        "classification",
        model_config={
            "input_size": np.array([224, 224]),
        },
    )

    metadata = exporter.load_metadata(result["export_dir"])

    assert metadata["model_config"]["input_size"] == [224, 224]


def test_empty_model_name_rejected(exporter, model_file):
    with pytest.raises(ValueError):
        exporter.export_model(
            model_file,
            "   ",
            "classification",
        )


def test_export_multiple_models(exporter, tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"

    first.write_bytes(b"first")
    second.write_bytes(b"second")

    exporter.export_model(first, "first_model", "classification")
    exporter.export_model(second, "second_model", "object_detection")

    summary = exporter.get_export_summary()

    assert summary["total_exports"] == 2
    assert summary["valid_exports"] == 2