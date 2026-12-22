
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from ultralytics import YOLO

from cv_engine.model_exporter import CVModelExporter


@pytest.mark.integration
def test_real_detection_model_export_and_reload(tmp_path):
    """Train a real YOLO model, export it, verify it, and predict."""

    dataset_dir = tmp_path / "dataset"

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(
            parents=True,
            exist_ok=True,
        )
        (dataset_dir / "labels" / split).mkdir(
            parents=True,
            exist_ok=True,
        )

    # Create small synthetic images and YOLO annotations.
    image_paths = []

    for split, count in (("train", 3), ("val", 2)):
        for index in range(count):
            image = np.zeros((160, 160, 3), dtype=np.uint8)

            x1 = 35 + index * 5
            y1 = 40
            x2 = 110 + index * 5
            y2 = 120

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                -1,
            )

            image_path = (
                dataset_dir / "images" / split /
                f"sample_{index}.jpg"
            )

            assert cv2.imwrite(str(image_path), image)

            # YOLO normalized bbox:
            # class_id x_center y_center width height
            x_center = ((x1 + x2) / 2) / 160
            y_center = ((y1 + y2) / 2) / 160
            width = (x2 - x1) / 160
            height = (y2 - y1) / 160

            label_path = (
                dataset_dir / "labels" / split /
                f"sample_{index}.txt"
            )

            label_path.write_text(
                f"0 {x_center} {y_center} {width} {height}\n",
                encoding="utf-8",
            )

            if split == "val":
                image_paths.append(image_path)

    data_yaml = dataset_dir / "data.yaml"

    dataset_config = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["custom_object"],
    }

    data_yaml.write_text(
        yaml.safe_dump(dataset_config, sort_keys=False),
        encoding="utf-8",
    )

    # Actual YOLO training.
    training_dir = tmp_path / "training"

    model = YOLO("yolo11n.pt")

    training_result = model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=160,
        batch=1,
        device="cpu",
        workers=0,
        project=str(training_dir),
        name="detection_export_test",
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    best_model_path = (
        Path(training_result.save_dir) / "weights" / "best.pt"
    )

    assert best_model_path.exists()
    assert best_model_path.stat().st_size > 0

    # Export the actual trained checkpoint.
    exporter = CVModelExporter(
        output_dir=tmp_path / "exports"
    )

    export_result = exporter.export_model(
        model_path=best_model_path,
        model_name="real_detection_model",
        task="object_detection",
        framework="ultralytics",
        class_names=["custom_object"],
        description="Real YOLO detection export integration test",
        version="1.0.0",
        metrics={
            "test": "real_training_export"
        },
        model_config={
            "architecture": "YOLO11n",
            "epochs": 1,
            "image_size": 160,
            "device": "cpu",
        },
    )

    assert export_result["success"] is True

    exported_model = Path(export_result["model_path"])
    metadata_path = Path(export_result["metadata_path"])

    assert exported_model.exists()
    assert exported_model.stat().st_size > 0
    assert metadata_path.exists()
    assert export_result["checksum"]

    # Verify metadata.
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["task"] == "object_detection"
    assert metadata["framework"] == "ultralytics"
    assert metadata["class_names"] == ["custom_object"]
    assert metadata["sha256"] == export_result["checksum"]

    # Verify exported artifact and checksum.
    verification = exporter.verify_export(
        export_result["export_dir"]
    )

    assert verification["valid"] is True
    assert verification["checksum_verified"] is True

    # Load the exported model independently.
    reloaded_model = YOLO(str(exported_model))

    prediction = reloaded_model.predict(
        source=str(image_paths[0]),
        imgsz=160,
        conf=0.10,
        device="cpu",
        verbose=False,
    )

    assert prediction
    assert len(prediction) == 1
    assert prediction[0].orig_shape == (160, 160)

    # Verify export summary.
    summary = exporter.get_export_summary()

    assert summary["total_exports"] == 1
    assert summary["valid_exports"] == 1
    assert summary["invalid_exports"] == 0

    print("\nReal detection export successful!")
    print("Exported model:", exported_model)
    print("Metadata:", metadata_path)
    print("Checksum verified:", verification["checksum_verified"])
    print("Exported model prediction successful!")
