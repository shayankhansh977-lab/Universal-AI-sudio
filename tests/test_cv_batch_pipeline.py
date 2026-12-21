
from pathlib import Path

import pytest

from cv_engine.batch_pipeline import CVBatchPipeline


class FakeDetectionEngine:
    DETECTION_TASKS = {
        "object_detection",
        "segmentation",
        "object_tracking",
    }

    task = "object_detection"

    def predict_image(
        self,
        image,
        confidence=0.25,
        image_size=640,
        output_path=None,
    ):
        image = Path(image)

        if image.stem == "broken":
            raise ValueError("Simulated prediction error.")

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"fake-annotated-image")

        return {
            "success": True,
            "task": self.task,
            "detections_count": 1,
            "detections": [
                {
                    "class_id": 0,
                    "label": "person",
                    "confidence": 0.90,
                    "bbox": [10, 20, 100, 200],
                }
            ],
            "annotated_image_path": (
                str(output_path) if output_path else None
            ),
        }


def create_images(folder, names):
    folder.mkdir(parents=True, exist_ok=True)

    paths = []

    for name in names:
        path = folder / name
        path.write_bytes(b"fake-image")
        paths.append(path)

    return paths


def create_pipeline(tmp_path, batch_size=2):
    pipeline = CVBatchPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(224, 224),
        batch_size=batch_size,
    )

    pipeline.prediction_engine = FakeDetectionEngine()

    return pipeline


def test_pipeline_batch_prediction(tmp_path):
    images = create_images(
        tmp_path / "images",
        ["one.jpg", "two.png", "three.jpeg"],
    )

    pipeline = create_pipeline(tmp_path)

    result = pipeline.predict_batch(images)

    assert result["success"] is True
    assert result["summary"]["total_images"] == 3
    assert result["summary"]["processed"] == 3
    assert result["summary"]["failed"] == 0

    assert pipeline.batch_prediction_result is result
    assert pipeline.prediction_result is result

    assert pipeline.history[-1]["stage"] == "batch_prediction"
    assert pipeline.history[-1]["status"] == "completed"


def test_pipeline_folder_prediction(tmp_path):
    folder = tmp_path / "dataset"

    create_images(folder, ["one.jpg", "two.png"])
    create_images(folder / "nested", ["three.webp"])

    pipeline = create_pipeline(tmp_path)

    result = pipeline.predict_folder(folder)

    assert result["summary"]["total_images"] == 3
    assert result["summary"]["processed"] == 3

    assert pipeline.history[-1]["details"]["prediction_type"] == "folder"


def test_pipeline_batch_prediction_handles_failures(tmp_path):
    images = create_images(
        tmp_path / "images",
        ["good.jpg", "broken.jpg"],
    )

    pipeline = create_pipeline(tmp_path)

    result = pipeline.predict_batch(images)

    assert result["summary"]["processed"] == 1
    assert result["summary"]["failed"] == 1


def test_pipeline_batch_status(tmp_path):
    pipeline = create_pipeline(tmp_path)

    status = pipeline.get_status()

    assert status["batch_prediction_available"] is False
    assert status["batch_prediction_engine_initialized"] is False
    assert status["batch_size"] == 2


def test_pipeline_batch_size_update(tmp_path):
    pipeline = create_pipeline(tmp_path)

    result = pipeline.set_batch_size(8)

    assert result["success"] is True
    assert pipeline.batch_size == 8
    assert pipeline.batch_prediction_engine is None


def test_pipeline_batch_size_validation(tmp_path):
    pipeline = create_pipeline(tmp_path)

    with pytest.raises(ValueError, match="batch_size"):
        pipeline.set_batch_size(0)


def test_pipeline_requires_prediction_model(tmp_path):
    pipeline = CVBatchPipeline(
        work_dir=tmp_path / "pipeline",
    )

    with pytest.raises(RuntimeError, match="Load a prediction model"):
        pipeline.predict_batch(["image.jpg"])


def test_pipeline_reset_clears_batch_state(tmp_path):
    images = create_images(
        tmp_path / "images",
        ["one.jpg"],
    )

    pipeline = create_pipeline(tmp_path)
    pipeline.predict_batch(images)

    assert pipeline.batch_prediction_result is not None

    result = pipeline.reset()

    assert result["success"] is True
    assert pipeline.batch_prediction_result is None
    assert pipeline.batch_prediction_engine is None
    assert pipeline.prediction_result is None
    assert not hasattr(pipeline, "prediction_engine")
