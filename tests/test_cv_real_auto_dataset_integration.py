
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_real_yolo_auto_dataset_integration(tmp_path):
    """
    Real integration test:
    Real images -> YOLO11n -> auto annotations
    -> YOLO dataset -> data.yaml -> training readiness.
    """

    pytest.importorskip("ultralytics")
    yaml = pytest.importorskip("yaml")

    from ultralytics.utils import ASSETS

    from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder

    assets_dir = Path(ASSETS)

    bus_image = assets_dir / "bus.jpg"
    zidane_image = assets_dir / "zidane.jpg"

    assert bus_image.is_file(), "Ultralytics bus.jpg asset not found."
    assert zidane_image.is_file(), "Ultralytics zidane.jpg asset not found."

    # Create a real temporary raw dataset.
    raw_dataset = tmp_path / "raw_dataset"
    raw_dataset.mkdir()

    shutil.copy2(
        bus_image,
        raw_dataset / "bus_1.jpg",
    )

    shutil.copy2(
        bus_image,
        raw_dataset / "bus_2.jpg",
    )

    shutil.copy2(
        zidane_image,
        raw_dataset / "zidane_1.jpg",
    )

    output_dir = tmp_path / "cv_auto_dataset"

    builder = CVAutoDatasetBuilder(
        output_dir=output_dir,
        model_path="yolo11n.pt",
        device="cpu",
        seed=42,
        checkpoint_interval=1,
    )

    progress_updates = []

    report = builder.build(
        dataset_path=raw_dataset,
        confidence=0.10,
        val_ratio=0.33,
        test_ratio=0.33,
        project_name="real_yolo_integration",
        resume=False,
        progress_callback=lambda data: progress_updates.append(data),
    )

    print("\nReal YOLO integration successful!")
    print("Source images:", report["total_source_images"])
    print("Annotated images:", report["successfully_annotated_images"])
    print("Failed images:", report["failed_images"])
    print("Detections:", report["total_detections"])
    print("Classes:", report["classes"])
    print("Dataset:", report["dataset_dir"])
    print("YAML:", report["data_yaml"])

    dataset_dir = Path(report["dataset_dir"])
    yaml_path = Path(report["data_yaml"])

    # 1. Verify successful annotation.
    assert report["success"] is True
    assert report["total_source_images"] == 3
    assert report["successfully_annotated_images"] == 3
    assert report["failed_images"] == 0
    assert report["total_detections"] > 0
    assert len(report["classes"]) > 0

    # 2. Verify processor completion.
    processing = report["annotation_processing"]

    assert processing["status"] == "completed"
    assert processing["successful"] == 3
    assert processing["failed"] == 0
    assert processing["detections"] > 0

    # 3. Verify generated dataset structure.
    assert dataset_dir.is_dir()
    assert yaml_path.is_file()

    for split in ("train", "val", "test"):
        image_dir = dataset_dir / "images" / split
        label_dir = dataset_dir / "labels" / split

        assert image_dir.is_dir()
        assert label_dir.is_dir()

        images = list(image_dir.glob("*"))
        labels = list(label_dir.glob("*.txt"))

        assert len(images) > 0
        assert len(images) == len(labels)

        # Every image must have its matching label file.
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            assert label_path.is_file()

            # Validate YOLO annotation format.
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines():
                parts = line.split()

                assert len(parts) == 5

                class_id = int(parts[0])
                coordinates = [float(value) for value in parts[1:]]

                assert 0 <= class_id < report["num_classes"]
                assert all(0 <= value <= 1 for value in coordinates)
                assert coordinates[2] > 0
                assert coordinates[3] > 0

    # 4. Verify split totals.
    total_split_images = sum(
        report["split_summary"][split]["images"]
        for split in ("train", "val", "test")
    )

    assert total_split_images == 3

    # 5. Verify YOLO YAML configuration.
    with yaml_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assert config["nc"] == report["num_classes"]
    assert config["names"]
    assert Path(config["path"]).resolve() == dataset_dir.resolve()

    for split in ("train", "val", "test"):
        split_path = dataset_dir / config[split]
        assert split_path.is_dir()

    # 6. Verify report and annotation cache.
    assert (dataset_dir / "dataset_report.json").is_file()
    assert Path(report["annotation_cache"]).is_dir()

    manifest_path = Path(processing["manifest_path"])
    assert manifest_path.is_file()

    assert progress_updates
    assert progress_updates[-1]["percentage"] == 100.0

    # 7. Dataset must be marked for human review.
    assert report["review_required"] is True

    print("\nAll real integration checks passed!")
