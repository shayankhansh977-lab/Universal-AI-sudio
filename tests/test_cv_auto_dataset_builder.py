
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

import cv_engine.auto_dataset_builder as builder_module
from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder


class FakeAutoAnnotator:
    """Fake YOLO annotator for isolated unit testing."""

    def __init__(self, *args, **kwargs):
        self.class_names = {
            0: "person",
            1: "car",
        }

    def load_model(self):
        return None

    def annotate_image(self, image_path, **kwargs):
        return {
            "success": True,
            "total_detections": 1,
            "detections": [
                {
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.95,
                    "bbox": {
                        "x_center": 0.5,
                        "y_center": 0.5,
                        "width": 0.3,
                        "height": 0.4,
                    },
                }
            ],
            "label_path": None,
        }


@pytest.fixture
def image_dataset(tmp_path):
    dataset = tmp_path / "raw_dataset"
    dataset.mkdir()

    for index in range(10):
        image = Image.new(
            "RGB",
            (128, 128),
            color=(index * 10, 100, 150),
        )
        image.save(dataset / f"image_{index}.jpg")

    return dataset


@pytest.fixture
def builder(tmp_path, monkeypatch):
    monkeypatch.setattr(
        builder_module,
        "AutoAnnotator",
        FakeAutoAnnotator,
    )

    return CVAutoDatasetBuilder(
        output_dir=str(tmp_path / "output"),
        model_path="fake_model.pt",
        device="cpu",
        seed=42,
    )


def test_builder_initialization(builder):
    assert builder is not None
    assert builder.device == "cpu"


def test_collect_images(builder, image_dataset):
    images = builder._collect_images(str(image_dataset))

    assert len(images) == 10
    assert all(path.exists() for path in images)


def test_collect_images_invalid_directory(builder, tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        builder._collect_images(str(tmp_path / "missing"))


def test_split_counts():
    counts = CVAutoDatasetBuilder._create_split_counts(
        total=100,
        val_ratio=0.1,
        test_ratio=0.1,
    )

    assert isinstance(counts, dict)
    assert counts["train"] + counts["val"] + counts["test"] == 100

    assert counts["train"] > 0
    assert counts["val"] > 0
    assert counts["test"] > 0


def test_build_creates_dataset(builder, image_dataset):
    result = builder.build(
        dataset_path=str(image_dataset),
        confidence=0.25,
        val_ratio=0.1,
        test_ratio=0.1,
        project_name="test_dataset",
    )

    dataset_dir = Path(result["dataset_dir"])

    assert dataset_dir.exists()
    assert (dataset_dir / "data.yaml").exists()
    assert (dataset_dir / "dataset_report.json").exists()

    for split in ("train", "val", "test"):
        assert (dataset_dir / "images" / split).exists()
        assert (dataset_dir / "labels" / split).exists()


def test_build_creates_yolo_labels(builder, image_dataset):
    result = builder.build(
        dataset_path=str(image_dataset),
        project_name="label_test",
    )

    dataset_dir = Path(result["dataset_dir"])

    label_files = list(
        (dataset_dir / "labels").rglob("*.txt")
    )

    assert len(label_files) == 10

    for label_file in label_files:
        content = label_file.read_text(
            encoding="utf-8"
        ).strip()

        assert content
        assert content.startswith("0 ")


def test_build_creates_valid_yaml(builder, image_dataset):
    result = builder.build(
        dataset_path=str(image_dataset),
        project_name="yaml_test",
    )

    dataset_dir = Path(result["dataset_dir"])

    with open(
        dataset_dir / "data.yaml",
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    assert config["nc"] == 1
    assert config["names"][0] == "person"
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    assert config["test"] == "images/test"


def test_build_creates_report(builder, image_dataset):
    result = builder.build(
        dataset_path=str(image_dataset),
        project_name="report_test",
    )

    report_path = (
        Path(result["dataset_dir"]) / "dataset_report.json"
    )

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert report["review_required"] is True


def test_get_last_result(builder, image_dataset):
    result = builder.build(
        dataset_path=str(image_dataset),
        project_name="last_result_test",
    )

    last_result = builder.get_last_result()

    assert last_result is not None
    assert last_result == result


def test_invalid_ratios(builder, image_dataset):
    with pytest.raises(ValueError):
        builder.build(
            dataset_path=str(image_dataset),
            val_ratio=0.8,
            test_ratio=0.5,
            project_name="invalid_ratio",
        )


def test_invalid_project_name(builder, image_dataset):
    with pytest.raises(ValueError):
        builder.build(
            dataset_path=str(image_dataset),
            project_name="../outside",
        )


def test_class_filter_is_passed(builder, image_dataset):
    result = builder.build(
        dataset_path=str(image_dataset),
        classes=[0],
        project_name="class_filter_test",
    )

    assert result is not None
