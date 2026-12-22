
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from cv_engine.workflow_manager import CVWorkflowManager


@pytest.fixture
def manager(tmp_path):
    return CVWorkflowManager(
        work_dir=str(tmp_path / "cv_workflow"),
        device="cpu",
    )


def create_file(path, content="test"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_manager_initialization(manager):
    assert manager.work_dir.exists()
    assert manager.dataset_dir.exists()
    assert manager.training_dir.exists()
    assert manager.evaluation_dir.exists()
    assert manager.export_dir.exists()
    assert manager.package_dir.exists()
    assert manager.state["status"] == "not_started"


def test_default_state(manager):
    state = manager.get_status()
    assert state["dataset_dir"] is None
    assert state["data_yaml"] is None
    assert state["best_model_path"] is None
    assert state["evaluation_result"] is None


def test_state_persistence(manager):
    manager.state["status"] = "model_trained"
    manager.state["best_model_path"] = "model.pt"
    manager._save_state()

    restored = CVWorkflowManager(
        work_dir=str(manager.work_dir),
        device="cpu",
    )

    assert restored.state["status"] == "model_trained"
    assert restored.state["best_model_path"] == "model.pt"


def test_invalid_raw_dataset(manager):
    with pytest.raises(FileNotFoundError):
        manager.prepare_dataset("missing_dataset")


def test_invalid_confidence(manager, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    with pytest.raises(ValueError):
        manager.prepare_dataset(
            raw_dataset_path=str(raw_dir),
            confidence=0,
        )


def test_invalid_dataset_split(manager, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    with pytest.raises(ValueError):
        manager.prepare_dataset(
            raw_dataset_path=str(raw_dir),
            val_ratio=0.7,
            test_ratio=0.4,
        )


def test_prepare_dataset_success(manager, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    dataset_dir = tmp_path / "generated"
    dataset_dir.mkdir()
    yaml_path = create_file(dataset_dir / "data.yaml", "path: .")
    report_path = create_file(dataset_dir / "report.json", "{}")

    fake_result = {
        "success": True,
        "dataset_dir": str(dataset_dir),
        "data_yaml": str(yaml_path),
        "report_path": str(report_path),
        "summary": {"images": 10},
    }

    with patch(
        "cv_engine.workflow_manager.CVAutoDatasetBuilder"
    ) as builder:
        builder.return_value.build.return_value = fake_result

        result = manager.prepare_dataset(str(raw_dir))

    assert result["success"] is True
    assert Path(result["data_yaml"]).exists()
    assert manager.state["status"] == "dataset_ready"


def test_prepare_dataset_invalid_builder_result(manager, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    with patch(
        "cv_engine.workflow_manager.CVAutoDatasetBuilder"
    ) as builder:
        builder.return_value.build.return_value = {
            "success": False,
            "error": "Annotation failed",
        }

        with pytest.raises(RuntimeError):
            manager.prepare_dataset(str(raw_dir))


def test_training_requires_dataset(manager):
    with pytest.raises(FileNotFoundError):
        manager.train_model()


def test_training_success(manager, tmp_path):
    yaml_path = create_file(tmp_path / "data.yaml", "path: .")
    model_path = create_file(tmp_path / "best.pt")

    manager.state["data_yaml"] = str(yaml_path)

    fake_result = {
        "best_model_path": str(model_path),
        "last_model_path": str(model_path),
        "status": "completed",
    }

    with patch(
        "cv_engine.workflow_manager.CVModelTrainer"
    ) as trainer:
        trainer.return_value.train_detection.return_value = fake_result

        result = manager.train_model(epochs=1, batch_size=1)

    assert result["success"] is True
    assert Path(result["best_model_path"]).exists()
    assert manager.state["status"] == "model_trained"


def test_invalid_training_parameters(manager):
    with pytest.raises(ValueError):
        manager.train_model(epochs=0)


def test_evaluation_requires_model(manager):
    with pytest.raises(FileNotFoundError):
        manager.evaluate_model()


def test_evaluation_success(manager, tmp_path):
    model_path = create_file(tmp_path / "best.pt")
    yaml_path = create_file(tmp_path / "data.yaml", "path: .")

    manager.state["best_model_path"] = str(model_path)
    manager.state["data_yaml"] = str(yaml_path)

    fake_result = {
        "metrics": {
            "map50": 0.85,
            "map50_95": 0.65,
        }
    }

    with patch(
        "cv_engine.workflow_manager.CVModelEvaluator"
    ) as evaluator:
        evaluator.return_value.evaluate_detection.return_value = fake_result

        result = manager.evaluate_model()

    assert result["success"] is True
    assert manager.state["status"] == "model_evaluated"


def test_export_success(manager, tmp_path):
    model_path = create_file(tmp_path / "best.pt")
    export_dir = tmp_path / "exported"
    export_dir.mkdir()

    manager.state["best_model_path"] = str(model_path)

    fake_result = {
        "success": True,
        "export_dir": str(export_dir),
    }

    with patch(
        "cv_engine.workflow_manager.CVModelExporter"
    ) as exporter:
        exporter.return_value.export_model.return_value = fake_result

        result = manager.export_model()

    assert result["success"] is True
    assert manager.state["status"] == "model_exported"


def test_package_creation_success(manager, tmp_path):
    export_dir = tmp_path / "exported"
    export_dir.mkdir()
    zip_path = create_file(tmp_path / "package.zip", "fake zip")

    manager.state["export_result"] = {
        "export_dir": str(export_dir)
    }

    fake_result = {
        "success": True,
        "zip_path": str(zip_path),
    }

    with patch(
        "cv_engine.workflow_manager.CVPackageExporter"
    ) as exporter:
        exporter.return_value.create_package.return_value = fake_result

        result = manager.create_package()

    assert result["success"] is True
    assert manager.state["status"] == "package_ready"


def test_available_model(manager, tmp_path):
    model_path = create_file(tmp_path / "best.pt")
    manager.state["best_model_path"] = str(model_path)

    assert manager.get_available_model() == str(model_path)


def test_reset_workflow(manager):
    manager.state["status"] = "model_trained"
    manager.state["best_model_path"] = "best.pt"

    state = manager.reset_workflow()

    assert state["status"] == "not_started"
    assert state["best_model_path"] is None


def test_reset_workflow_delete_outputs(manager, tmp_path):
    create_file(manager.dataset_dir / "sample.txt")

    manager.reset_workflow(delete_outputs=True)

    assert manager.dataset_dir.exists()
    assert list(manager.dataset_dir.iterdir()) == []


def test_corrupted_state_file(tmp_path):
    work_dir = tmp_path / "broken_workflow"
    work_dir.mkdir()
    state_path = work_dir / "workflow_state.json"
    state_path.write_text("{invalid json", encoding="utf-8")

    manager = CVWorkflowManager(work_dir=str(work_dir))

    assert manager.state["status"] == "not_started"


def test_state_file_is_valid_json(manager):
    manager.state["status"] = "dataset_ready"
    manager._save_state()

    with manager.state_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["status"] == "dataset_ready"
