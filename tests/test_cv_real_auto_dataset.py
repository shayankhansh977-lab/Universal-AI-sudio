
import os
import shutil
from pathlib import Path

import pytest


def _find_ultralytics_assets():
    """Find sample images included with Ultralytics."""

    import ultralytics

    package_dir = Path(ultralytics.__file__).resolve().parent

    possible_dirs = [
        package_dir / "assets",
        package_dir.parent / "assets",
        Path.cwd() / "assets",
        Path.cwd() / "ultralytics" / "assets",
    ]

    for directory in possible_dirs:
        bus_image = directory / "bus.jpg"
        zidane_image = directory / "zidane.jpg"

        if bus_image.is_file() and zidane_image.is_file():
            return bus_image, zidane_image

    return None


@pytest.mark.integration
def test_real_yolo_auto_dataset_generation(tmp_path):
    """
    Real integration test:

    Real images
    -> Actual pretrained YOLO inference
    -> Real annotations
    -> YOLO dataset generation
    -> YAML and report verification
    """

    pytest.importorskip("ultralytics")
    pytest.importorskip("yaml")

    from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder

    assets = _find_ultralytics_assets()

    if assets is None:
        pytest.skip(
            "Ultralytics bus.jpg and zidane.jpg sample images "
            "were not found."
        )

    bus_image, zidane_image = assets

    # Create a raw unlabeled dataset.
    raw_dataset = tmp_path / "raw_images"
    raw_dataset.mkdir(parents=True)

    image_sources = [
        (bus_image, "bus_01.jpg"),
        (zidane_image, "zidane_01.jpg"),
        (bus_image, "bus_02.jpg"),
    ]

    for source, filename in image_sources:
        shutil.copy2(
            source,
            raw_dataset / filename,
        )

    # Use actual pretrained YOLO model.
    model_path = os.environ.get(
        "CV_YOLO_MODEL",
        "yolo11n.pt",
    )

    builder = CVAutoDatasetBuilder(
        output_dir=tmp_path / "generated_datasets",
        model_path=model_path,
        device="cpu",
        seed=42,
    )

    # Build actual annotated dataset.
    result = builder.build(
        dataset_path=raw_dataset,
        confidence=0.10,
        classes=None,
        val_ratio=0.33,
        test_ratio=0.33,
        project_name="real_yolo_dataset",
    )

    # Verify build result.
    assert result["success"] is True
    assert result["task"] == "object_detection"
    assert result["review_required"] is True

    assert result["total_detections"] > 0
    assert result["num_classes"] > 0

    assert result["prepared_dataset"]
    assert result["dataset_dir"] == result["prepared_dataset"]

    dataset_dir = Path(result["prepared_dataset"])

    assert dataset_dir.exists()
    assert dataset_dir.is_dir()

    # Verify all YOLO split directories.
    for split in ("train", "val", "test"):
        images_dir = dataset_dir / "images" / split
        labels_dir = dataset_dir / "labels" / split

        assert images_dir.is_dir()
        assert labels_dir.is_dir()

        image_files = list(images_dir.glob("*"))
        label_files = list(labels_dir.glob("*.txt"))

        assert len(image_files) > 0
        assert len(image_files) == len(label_files)

    # Verify generated labels contain actual detections.
    all_labels = []

    for split in ("train", "val", "test"):
        labels_dir = dataset_dir / "labels" / split

        for label_file in labels_dir.glob("*.txt"):
            content = label_file.read_text(
                encoding="utf-8"
            ).strip()

            if content:
                all_labels.extend(content.splitlines())

    assert len(all_labels) > 0

    for line in all_labels:
        values = line.split()

        assert len(values) == 5

        class_id = int(values[0])
        coordinates = [float(value) for value in values[1:]]

        assert 0 <= class_id < result["num_classes"]

        for coordinate in coordinates:
            assert 0 <= coordinate <= 1

    # Verify generated YOLO YAML.
    yaml_path = Path(result["data_yaml"])

    assert yaml_path.is_file()

    import yaml

    with yaml_path.open("r", encoding="utf-8") as file:
        yaml_config = yaml.safe_load(file)

    assert yaml_config["nc"] == result["num_classes"]
    assert len(yaml_config["names"]) == result["num_classes"]

    assert yaml_config["train"] == "images/train"
    assert yaml_config["val"] == "images/val"
    assert yaml_config["test"] == "images/test"

    # Verify JSON report.
    report_path = dataset_dir / "dataset_report.json"

    assert report_path.is_file()

    import json

    with report_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["success"] is True
    assert saved_report["total_detections"] > 0
    assert saved_report["num_classes"] > 0

    # Verify builder state.
    last_result = builder.get_last_result()

    assert last_result is not None
    assert last_result["prepared_dataset"] == result["prepared_dataset"]

    print("\nReal YOLO auto dataset generation successful!")
    print(f"Images: {result['annotation_summary']['total_images']}")
    print(f"Detections: {result['total_detections']}")
    print(f"Classes: {result['classes']}")
    print(f"Dataset: {dataset_dir}")
    print(f"YAML: {yaml_path}")
