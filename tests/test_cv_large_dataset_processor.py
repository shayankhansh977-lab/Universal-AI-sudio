
import json
from pathlib import Path

import pytest

from cv_engine.large_dataset_processor import LargeDatasetProcessor


class FakeAnnotator:
    def __init__(self):
        self.calls = []

    def annotate_image(
        self,
        image_path,
        confidence=0.25,
        classes=None,
    ):
        self.calls.append(image_path)

        if "corrupt" in Path(image_path).name:
            raise ValueError("Corrupt image")

        return {
            "success": True,
            "detections": [
                {
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.95,
                    "bbox": {
                        "x_center": 0.5,
                        "y_center": 0.5,
                        "width": 0.4,
                        "height": 0.6,
                    },
                }
            ],
        }


@pytest.fixture
def dataset(tmp_path):
    source = tmp_path / "raw_dataset"
    source.mkdir()

    for name in [
        "image1.jpg",
        "image2.jpg",
        "image3.png",
        "corrupt.jpg",
    ]:
        (source / name).write_bytes(b"fake image")

    return source


def test_processes_images_and_saves_labels(tmp_path, dataset):
    annotator = FakeAnnotator()

    processor = LargeDatasetProcessor(
        annotator,
        output_dir=tmp_path / "output",
    )

    report = processor.process_dataset(dataset)

    assert report["total_images"] == 4
    assert report["successful"] == 3
    assert report["failed"] == 1
    assert report["detections"] == 3

    labels = list((tmp_path / "output" / "labels").glob("*.txt"))

    assert len(labels) == 3

    for label in labels:
        content = label.read_text(encoding="utf-8")
        assert content.startswith("0 ")
        assert len(content.split()) == 5


def test_manifest_and_checkpoint_are_created(tmp_path, dataset):
    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
        checkpoint_interval=2,
    )

    processor.process_dataset(dataset)

    assert (tmp_path / "output" / "manifest.jsonl").exists()
    assert (tmp_path / "output" / "checkpoint.json").exists()
    assert (tmp_path / "output" / "processing_report.json").exists()

    checkpoint = json.loads(
        (tmp_path / "output" / "checkpoint.json").read_text()
    )

    assert checkpoint["status"] == "completed"
    assert checkpoint["total_images"] == 4


def test_resume_skips_successful_images(tmp_path, dataset):
    annotator = FakeAnnotator()

    processor = LargeDatasetProcessor(
        annotator,
        output_dir=tmp_path / "output",
    )

    first_report = processor.process_dataset(dataset)

    first_call_count = len(annotator.calls)

    assert first_call_count == 4
    assert first_report["successful"] == 3

    second_report = processor.process_dataset(
        dataset,
        resume=True,
    )

    assert len(annotator.calls) == first_call_count + 1
    assert second_report["skipped"] == 3
    assert second_report["failed"] == 1


def test_progress_callback(tmp_path, dataset):
    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    progress_updates = []

    processor.process_dataset(
        dataset,
        progress_callback=lambda data: progress_updates.append(data),
    )

    assert len(progress_updates) == 4
    assert progress_updates[-1]["percentage"] == 100.0


def test_invalid_confidence_is_rejected(tmp_path, dataset):
    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    with pytest.raises(ValueError):
        processor.process_dataset(
            dataset,
            confidence=1.5,
        )


def test_empty_dataset_is_rejected(tmp_path):
    dataset = tmp_path / "empty"
    dataset.mkdir()

    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    with pytest.raises(ValueError):
        processor.process_dataset(dataset)


def test_max_images_limit(tmp_path, dataset):
    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    report = processor.process_dataset(
        dataset,
        max_images=2,
    )

    assert report["total_images"] == 2
    assert report["processed"] == 2


def test_invalid_detection_is_skipped(tmp_path, dataset):
    class InvalidDetectionAnnotator:
        def annotate_image(self, **kwargs):
            return {
                "success": True,
                "detections": [
                    {
                        "class_id": 0,
                        "bbox": {
                            "x_center": 0.5,
                            "y_center": 0.5,
                            "width": 0.4,
                            "height": 0.6,
                        },
                    },
                    {
                        "class_id": -1,
                        "bbox": {
                            "x_center": 0.5,
                            "y_center": 0.5,
                            "width": 0.4,
                            "height": 0.6,
                        },
                    },
                ],
            }

    processor = LargeDatasetProcessor(
        InvalidDetectionAnnotator(),
        output_dir=tmp_path / "output",
    )

    report = processor.process_dataset(
        dataset,
        max_images=1,
    )

    assert report["successful"] == 1
    assert report["detections"] == 1
    assert report["invalid_detections"] == 1


def test_invalid_classes_are_rejected(tmp_path, dataset):
    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    with pytest.raises(ValueError):
        processor.process_dataset(
            dataset,
            classes=[-1],
        )


def test_nested_dataset_images(tmp_path):
    dataset = tmp_path / "raw"
    nested = dataset / "folder_a" / "folder_b"
    nested.mkdir(parents=True)

    (nested / "image.jpg").write_bytes(b"fake")

    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    images = processor._scan_images(dataset)

    assert len(images) == 1
    assert images[0].name == "image.jpg"


def test_duplicate_names_have_unique_labels(tmp_path):
    dataset = tmp_path / "raw"
    (dataset / "folder_a").mkdir(parents=True)
    (dataset / "folder_b").mkdir(parents=True)

    (dataset / "folder_a" / "image.jpg").write_bytes(b"a")
    (dataset / "folder_b" / "image.jpg").write_bytes(b"b")

    processor = LargeDatasetProcessor(
        FakeAnnotator(),
        output_dir=tmp_path / "output",
    )

    report = processor.process_dataset(dataset)

    assert report["successful"] == 2

    labels = list((tmp_path / "output" / "labels").glob("*.txt"))
    assert len(labels) == 2
    assert labels[0].name != labels[1].name
