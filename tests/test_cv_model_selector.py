
import pytest

from cv_engine.model_selector import CVModelSelector


@pytest.fixture
def selector():
    return CVModelSelector()


def test_supported_tasks(selector):
    tasks = selector.get_supported_tasks()

    assert "image_classification" in tasks
    assert "object_detection" in tasks
    assert "image_segmentation" in tasks
    assert "video_classification" in tasks


def test_task_normalization():
    assert (
        CVModelSelector.normalize_task("classification")
        == "image_classification"
    )

    assert (
        CVModelSelector.normalize_task("object detection")
        == "object_detection"
    )


def test_invalid_task():
    with pytest.raises(ValueError):
        CVModelSelector.normalize_task("unknown_task")


def test_get_classification_models(selector):
    models = selector.get_models_for_task("classification")

    assert len(models) == 3
    assert models[0]["model_id"] == "mobilenet_v3_small"


def test_get_detection_models(selector):
    models = selector.get_models_for_task("object_detection")

    assert len(models) == 2
    assert models[0]["model_id"] == "yolo11n.pt"


def test_get_segmentation_models(selector):
    models = selector.get_models_for_task("image_segmentation")

    assert models[0]["model_id"] == "yolo11n-seg.pt"


def test_get_model_info():
    model = CVModelSelector.get_model_info("yolo11n.pt")

    assert model is not None
    assert model["name"] == "YOLO11n"


def test_unknown_model():
    assert CVModelSelector.get_model_info("unknown_model") is None


def test_select_model_for_cpu(selector):
    result = selector.select_model(
        task="object_detection",
        dataset_info={
            "total_images": 1000,
            "num_classes": 3,
        },
        hardware_info={
            "cpu_cores": 4,
            "ram_gb": 8,
            "device": "cpu",
        },
    )

    assert result["task"] == "object_detection"
    assert result["best_model"]["model_id"] == "yolo11n.pt"
    assert len(result["recommendations"]) == 2


def test_classification_recommendation(selector):
    result = selector.select_model(
        task="classification",
        dataset_info={
            "total_images": 500,
            "classes": ["cat", "dog"],
        },
        hardware_info={
            "cpu_cores": 4,
            "ram_gb": 8,
            "device": "cpu",
        },
    )

    assert result["best_model"]["model_id"] == "mobilenet_v3_small"
    assert result["dataset_summary"]["class_count"] == 2


def test_low_ram_warning(selector):
    result = selector.select_model(
        task="classification",
        dataset_info={"total_images": 100},
        hardware_info={
            "cpu_cores": 2,
            "ram_gb": 2,
            "device": "cpu",
        },
    )

    assert any(
        "RAM" in warning
        for warning in result["warnings"]
    )


def test_video_classification_warning(selector):
    result = selector.select_model(
        task="video_classification",
        hardware_info={
            "cpu_cores": 4,
            "ram_gb": 8,
            "device": "cpu",
        },
    )

    assert result["best_model"]["model_id"] == "r3d_18"

    assert any(
        "video" in warning.lower()
        for warning in result["warnings"]
    )


def test_recommend_model_alias(selector):
    result = selector.recommend_model(
        "object_detection",
        hardware_info={
            "cpu_cores": 4,
            "ram_gb": 8,
            "device": "cpu",
        },
    )

    assert result["best_model"]["name"] == "YOLO11n"


def test_invalid_dataset_info(selector):
    with pytest.raises(ValueError):
        selector.select_model(
            "classification",
            dataset_info="invalid",
        )


def test_hardware_detection(selector):
    hardware = selector.detect_hardware()

    assert hardware["cpu_cores"] >= 1
    assert hardware["device"] == "cpu"
    assert "system" in hardware
