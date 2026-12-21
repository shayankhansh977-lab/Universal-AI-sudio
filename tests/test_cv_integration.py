
import json
from pathlib import Path

import pytest

import cv_engine.integration as integration
from cv_engine.integration import CVPipeline


@pytest.fixture
def pipeline(tmp_path):
    return CVPipeline(work_dir=tmp_path / "cv_pipeline")


# ---------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------

def test_pipeline_initialization(pipeline):
    assert pipeline.device == "cpu"
    assert pipeline.dataset_path is None
    assert pipeline.history == []
    assert pipeline.automl is None

    expected_dirs = [
        pipeline.upload_dir,
        pipeline.extracted_dir,
        pipeline.annotation_dir,
        pipeline.preprocessed_dir,
        pipeline.split_dir,
        pipeline.report_dir,
        pipeline.export_dir,
        pipeline.package_dir,
        pipeline.training_dir,
    ]

    for directory in expected_dirs:
        assert directory.exists()
        assert directory.is_dir()


def test_custom_device_and_image_size(tmp_path):
    pipeline = CVPipeline(
        work_dir=tmp_path / "custom",
        device="cpu",
        image_size=(320, 320),
    )

    assert pipeline.image_size == (320, 320)


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "task, expected",
    [
        ("classification", "image_classification"),
        ("image-classification", "image_classification"),
        ("object detection", "object_detection"),
        ("detection", "object_detection"),
        ("segmentation", "segmentation"),
        ("tracking", "object_tracking"),
        (None, None),
    ],
)
def test_normalize_task(task, expected):
    assert CVPipeline._normalize_task(task) == expected


def test_safe_name():
    assert CVPipeline._safe_name("My CV Model!") == "My_CV_Model"


def test_extract_model_name():
    assert CVPipeline._extract_model_name(
        {"model_name": "yolo11n"}
    ) == "yolo11n"

    assert CVPipeline._extract_model_name(
        {"recommended_model": {"name": "mobilenet_v3_small"}}
    ) == "mobilenet_v3_small"


def test_record_history(pipeline):
    pipeline._record(
        "dataset_analysis",
        "completed",
        {"images": 10},
    )

    assert len(pipeline.history) == 1
    assert pipeline.history[0]["stage"] == "dataset_analysis"
    assert pipeline.history[0]["status"] == "completed"
    assert pipeline.history[0]["details"]["images"] == 10


def test_require_success():
    CVPipeline._require_success(
        {"success": True},
        "Test",
    )

    with pytest.raises(RuntimeError):
        CVPipeline._require_success(
            {"success": False, "error": "Failed"},
            "Test",
        )


# ---------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------

def test_load_dataset_directory(pipeline, tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    monkeypatch.setattr(
        integration,
        "scan_dataset",
        lambda path: {
            "images": [],
            "videos": [],
            "archives": [],
            "unsupported": [],
        },
    )

    result = pipeline.load_dataset_directory(dataset)

    assert pipeline.dataset_path == dataset
    assert result["success"] is True
    assert result["dataset_path"] == str(dataset)
    assert pipeline.history[-1]["stage"] == "dataset_loading"


def test_load_nonexistent_dataset(pipeline, tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.load_dataset_directory(
            tmp_path / "missing_dataset"
        )


def test_load_file_instead_of_directory(pipeline, tmp_path):
    file_path = tmp_path / "dataset.txt"
    file_path.write_text("test")

    with pytest.raises(NotADirectoryError):
        pipeline.load_dataset_directory(file_path)


def test_upload_empty_dataset(pipeline):
    with pytest.raises(ValueError):
        pipeline.upload_dataset([])


def test_analysis_without_dataset(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.analyze()


def test_validation_without_dataset(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.validate()


def test_task_detection_without_dataset(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.detect_task()


# ---------------------------------------------------------
# ANALYSIS / VALIDATION / TASK DETECTION
# ---------------------------------------------------------

def test_analyze_dataset(pipeline, tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    pipeline.dataset_path = dataset

    analysis = {
        "summary": {
            "total_images": 10,
            "valid_images": 10,
        }
    }

    monkeypatch.setattr(
        integration,
        "analyze_dataset",
        lambda *args, **kwargs: analysis,
    )

    monkeypatch.setattr(
        integration,
        "save_analysis_report",
        lambda report, output_path: Path(output_path),
    )

    result = pipeline.analyze()

    assert result["analysis"] == analysis
    assert pipeline.analysis == analysis
    assert pipeline.history[-1]["stage"] == "dataset_analysis"


def test_validate_dataset(pipeline, tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    pipeline.dataset_path = dataset

    validation = {
        "valid": True,
        "readiness": 95,
        "errors": [],
        "warnings": [],
    }

    monkeypatch.setattr(
        integration,
        "validate_dataset",
        lambda path: validation,
    )

    result = pipeline.validate()

    assert result["valid"] is True
    assert pipeline.validation == validation
    assert pipeline.history[-1]["status"] == "completed"


def test_detect_task(pipeline, tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    pipeline.dataset_path = dataset

    task_result = {
        "task": "image_classification",
        "confidence": 0.95,
    }

    monkeypatch.setattr(
        integration,
        "detect_cv_task",
        lambda path: task_result,
    )

    result = pipeline.detect_task()

    assert result["task"] == "image_classification"
    assert pipeline.task_result == task_result


# ---------------------------------------------------------
# PREPROCESSING / SPLITTING PRECONDITIONS
# ---------------------------------------------------------

def test_preprocess_without_dataset(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.preprocess()


def test_split_without_preprocessing(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.split()


def test_has_existing_splits(tmp_path):
    dataset = tmp_path / "dataset"

    (dataset / "train").mkdir(parents=True)
    (dataset / "val").mkdir()

    assert CVPipeline._has_existing_splits(dataset) is True


def test_missing_existing_splits(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    assert CVPipeline._has_existing_splits(dataset) is False


# ---------------------------------------------------------
# DETECTION YAML
# ---------------------------------------------------------

def test_create_detection_yaml(pipeline, tmp_path):
    dataset = tmp_path / "yolo_dataset"

    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "images" / "val").mkdir(parents=True)
    (dataset / "labels" / "train").mkdir(parents=True)

    label_file = dataset / "labels" / "train" / "image1.txt"

    label_file.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "1 0.4 0.4 0.1 0.1\n",
        encoding="utf-8",
    )

    yaml_path, class_names = pipeline._create_detection_yaml(
        dataset
    )

    assert Path(yaml_path).exists()
    assert class_names == ["class_0", "class_1"]

    content = Path(yaml_path).read_text(encoding="utf-8")

    assert "nc: 2" in content
    assert "train: images/train" in content
    assert "val: images/val" in content


def test_detection_yaml_with_custom_names(pipeline, tmp_path):
    dataset = tmp_path / "yolo_dataset"

    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "images" / "val").mkdir(parents=True)
    (dataset / "labels" / "train").mkdir(parents=True)

    yaml_path, names = pipeline._create_detection_yaml(
        dataset,
        class_names=["person", "car"],
    )

    assert names == ["person", "car"]

    content = Path(yaml_path).read_text(encoding="utf-8")

    assert '"person"' in content
    assert '"car"' in content


def test_detection_yaml_missing_images(pipeline, tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    with pytest.raises(FileNotFoundError):
        pipeline._create_detection_yaml(dataset)


def test_detection_yaml_missing_labels(pipeline, tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "images" / "val").mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        pipeline._create_detection_yaml(dataset)


def test_detection_yaml_invalid_class_ids(pipeline, tmp_path):
    dataset = tmp_path / "dataset"

    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "images" / "val").mkdir(parents=True)
    (dataset / "labels" / "train").mkdir(parents=True)

    (dataset / "labels" / "train" / "image.txt").write_text(
        "2 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        pipeline._create_detection_yaml(dataset)


# ---------------------------------------------------------
# TRAINING PRECONDITIONS
# ---------------------------------------------------------

def test_training_without_model_name(pipeline, tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    pipeline.split_result = {
        "dataset_dir": str(dataset),
    }

    with pytest.raises(ValueError):
        pipeline.train_model(
            task="image_classification"
        )


def test_training_without_split(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.train_model(
            task="image_classification",
            model_name="mobilenet_v3_small",
        )


def test_training_unsupported_task(pipeline):
    with pytest.raises(NotImplementedError):
        pipeline.train_model(
            task="video_classification",
            model_name="r3d_18",
        )


# ---------------------------------------------------------
# EVALUATION / COMPARISON PRECONDITIONS
# ---------------------------------------------------------

def test_classification_evaluation_requires_labels(pipeline):
    with pytest.raises(ValueError):
        pipeline.evaluate_model(
            task="image_classification"
        )


def test_detection_evaluation_requires_model(pipeline):
    with pytest.raises(ValueError):
        pipeline.evaluate_model(
            task="object_detection"
        )


def test_comparison_requires_two_models(pipeline):
    with pytest.raises(ValueError):
        pipeline.compare_models(
            models=[],
            task="image_classification",
        )


def test_comparison_requires_metrics(pipeline):
    with pytest.raises(ValueError):
        pipeline.compare_models(
            models=[
                {"name": "model_a"},
                {"name": "model_b"},
            ],
            task="image_classification",
        )


# ---------------------------------------------------------
# EXPORT / PREDICTION / PACKAGE PRECONDITIONS
# ---------------------------------------------------------

def test_export_requires_model(pipeline):
    with pytest.raises(ValueError):
        pipeline.export_model(
            task="object_detection"
        )


def test_prediction_requires_loaded_model(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.predict_image(
            image="test.jpg"
        )


def test_video_prediction_requires_loaded_model(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.predict_video(
            video_path="test.mp4",
            output_path="output.mp4",
        )


def test_package_requires_export(pipeline):
    with pytest.raises(RuntimeError):
        pipeline.create_model_package()


# ---------------------------------------------------------
# AUTOML
# ---------------------------------------------------------

def test_create_automl(pipeline):
    automl = pipeline.create_automl()

    assert automl is not None
    assert pipeline.automl is automl

    registered = automl.get_registered_steps()

    assert isinstance(registered, (list, dict, tuple, set))


def test_automl_optional_annotation_skipped(pipeline):
    result = pipeline._automl_annotation({})

    assert result["status"] == "skipped"


def test_automl_optional_tuning_skipped(pipeline):
    result = pipeline._automl_tuning({})

    assert result["status"] == "skipped"


def test_automl_optional_comparison_skipped(pipeline):
    result = pipeline._automl_comparison({})

    assert result["status"] == "skipped"


def test_automl_optional_prediction_skipped(pipeline):
    result = pipeline._automl_prediction({})

    assert result["status"] == "skipped"


# ---------------------------------------------------------
# STATUS / RESET
# ---------------------------------------------------------

def test_get_status(pipeline):
    status = pipeline.get_status()

    assert status["dataset_path"] is None
    assert status["analysis_available"] is False
    assert status["training_available"] is False
    assert status["automl_initialized"] is False


def test_reset_pipeline(pipeline, tmp_path):
    pipeline.dataset_path = tmp_path
    pipeline.analysis = {"summary": {}}
    pipeline.history.append({"stage": "test"})

    result = pipeline.reset()

    assert result["success"] is True
    assert pipeline.dataset_path is None
    assert pipeline.analysis is None
    assert pipeline.history == []
    assert pipeline.automl is None


def test_reset_clears_and_recreates_directories(pipeline):
    old_work_dir = pipeline.work_dir

    result = pipeline.reset(clear_outputs=True)

    assert result["success"] is True
    assert result["outputs_cleared"] is True
    assert pipeline.work_dir.exists()
    assert pipeline.upload_dir.exists()
    assert pipeline.export_dir.exists()
    assert old_work_dir == pipeline.work_dir
