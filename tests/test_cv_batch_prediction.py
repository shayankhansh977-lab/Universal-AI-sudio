
import csv
import json
from pathlib import Path

import pytest

from cv_engine.batch_prediction import CVBatchPredictionEngine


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
            raise ValueError("Simulated image processing error.")

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"fake-image")

        return {
            "success": True,
            "task": self.task,
            "detections_count": 1,
            "detections": [
                {
                    "class_id": 0,
                    "label": "person",
                    "confidence": 0.91,
                    "bbox": [10, 20, 100, 200],
                }
            ],
            "annotated_image_path": (
                str(output_path) if output_path else None
            ),
        }


class FakeClassificationEngine:
    DETECTION_TASKS = FakeDetectionEngine.DETECTION_TASKS

    task = "classification"
    class_names = ["cats", "dogs"]

    def predict_classification(
        self,
        image,
        model=None,
        image_size=224,
        class_names=None,
        top_k=5,
    ):
        image = Path(image)

        if image.stem == "broken":
            raise ValueError("Simulated classification error.")

        confidence = 0.95 if image.stem == "cat" else 0.40
        label = "cats" if image.stem == "cat" else "dogs"

        return {
            "success": True,
            "task": "classification",
            "predicted_class": label,
            "confidence": confidence,
            "predictions": [
                {
                    "class_id": 0 if label == "cats" else 1,
                    "label": label,
                    "confidence": confidence,
                }
            ],
        }


def create_image_files(folder, names):
    folder.mkdir(parents=True, exist_ok=True)

    paths = []

    for name in names:
        path = folder / name
        path.write_bytes(b"fake-image-content")
        paths.append(path)

    return paths


def test_batch_detection_multiple_images(tmp_path):
    images = create_image_files(
        tmp_path / "images",
        ["one.jpg", "two.png", "three.jpeg"],
    )

    engine = CVBatchPredictionEngine(
        prediction_engine=FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
        batch_size=2,
    )

    result = engine.predict_images(images)

    assert result["success"] is True
    assert result["summary"]["total_images"] == 3
    assert result["summary"]["processed"] == 3
    assert result["summary"]["failed"] == 0
    assert result["summary"]["batches_processed"] == 2

    assert len(result["results"]) == 3
    assert all(item["status"] == "completed" for item in result["results"])

    assert Path(result["reports"]["json_report"]).exists()
    assert Path(result["reports"]["csv_report"]).exists()


def test_batch_folder_recursive_scan(tmp_path):
    folder = tmp_path / "dataset"

    create_image_files(
        folder,
        ["first.jpg", "second.png"],
    )

    create_image_files(
        folder / "nested",
        ["third.webp"],
    )

    (folder / "notes.txt").write_text("not an image")

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_folder(folder)

    assert result["summary"]["total_images"] == 3
    assert result["summary"]["processed"] == 3


def test_batch_folder_non_recursive(tmp_path):
    folder = tmp_path / "dataset"

    create_image_files(folder, ["first.jpg"])
    create_image_files(folder / "nested", ["second.jpg"])

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_folder(
        folder,
        recursive=False,
    )

    assert result["summary"]["total_images"] == 1


def test_batch_handles_individual_failures(tmp_path):
    images = create_image_files(
        tmp_path / "images",
        ["good.jpg", "broken.jpg", "another.png"],
    )

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_images(images)

    assert result["summary"]["total_images"] == 3
    assert result["summary"]["processed"] == 2
    assert result["summary"]["failed"] == 1

    failed = [
        item for item in result["results"]
        if item["status"] == "failed"
    ]

    assert len(failed) == 1
    assert "Simulated image processing error" in failed[0]["error"]


def test_classification_confidence_threshold(tmp_path):
    images = create_image_files(
        tmp_path / "images",
        ["cat.jpg", "dog.jpg"],
    )

    engine = CVBatchPredictionEngine(
        FakeClassificationEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_images(
        images,
        min_confidence=0.80,
    )

    assert result["summary"]["processed"] == 2
    assert result["summary"]["low_confidence"] == 1

    statuses = [item["status"] for item in result["results"]]

    assert statuses == ["completed", "low_confidence"]


def test_json_report_contains_all_results(tmp_path):
    images = create_image_files(
        tmp_path / "images",
        ["one.jpg", "two.jpg"],
    )

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_images(images)

    report_path = Path(result["reports"]["json_report"])
    saved = json.loads(report_path.read_text(encoding="utf-8"))

    assert len(saved) == 2
    assert saved[0]["filename"] == "one.jpg"


def test_csv_report_contains_prediction_rows(tmp_path):
    images = create_image_files(
        tmp_path / "images",
        ["one.jpg", "two.jpg"],
    )

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_images(images)

    with open(
        result["reports"]["csv_report"],
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["filename"] == "one.jpg"
    assert rows[0]["detections_count"] == "1"


def test_unsupported_image_extension_rejected(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("not an image")

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    with pytest.raises(ValueError, match="Unsupported image format"):
        engine.predict_images([file_path])


def test_missing_image_rejected(tmp_path):
    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    with pytest.raises(FileNotFoundError):
        engine.predict_images([tmp_path / "missing.jpg"])


def test_empty_folder_rejected(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    with pytest.raises(ValueError, match="No supported images"):
        engine.predict_folder(folder)


def test_invalid_batch_size_rejected(tmp_path):
    with pytest.raises(ValueError, match="batch_size"):
        CVBatchPredictionEngine(
            FakeDetectionEngine(),
            output_dir=tmp_path / "outputs",
            batch_size=0,
        )


def test_invalid_confidence_rejected(tmp_path):
    image = create_image_files(
        tmp_path / "images",
        ["one.jpg"],
    )

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    with pytest.raises(ValueError, match="confidence"):
        engine.predict_images(
            image,
            confidence=1.5,
        )


def test_last_result_is_available(tmp_path):
    images = create_image_files(
        tmp_path / "images",
        ["one.jpg"],
    )

    engine = CVBatchPredictionEngine(
        FakeDetectionEngine(),
        output_dir=tmp_path / "outputs",
    )

    result = engine.predict_images(images)

    assert engine.get_last_result() is result
