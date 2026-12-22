
from pathlib import Path
import shutil
import json

import pytest

pytestmark = pytest.mark.integration


def test_real_yolo_detection_training(tmp_path):
    """
    Real CPU integration:
    Raw images -> YOLO auto annotation -> dataset
    -> actual YOLO11n training -> checkpoints.
    """

    pytest.importorskip("ultralytics")
    pytest.importorskip("yaml")

    from ultralytics.utils import ASSETS

    from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder
    from cv_engine.model_trainer import CVModelTrainer

    # --------------------------------------------------
    # 1. Prepare real sample images
    # --------------------------------------------------

    assets_dir = Path(ASSETS)

    bus_image = assets_dir / "bus.jpg"
    zidane_image = assets_dir / "zidane.jpg"

    assert bus_image.is_file()
    assert zidane_image.is_file()

    raw_dataset = tmp_path / "raw_dataset"
    raw_dataset.mkdir()

    shutil.copy2(bus_image, raw_dataset / "bus_1.jpg")
    shutil.copy2(bus_image, raw_dataset / "bus_2.jpg")
    shutil.copy2(zidane_image, raw_dataset / "zidane_1.jpg")

    # --------------------------------------------------
    # 2. Generate dataset using actual YOLO11n
    # --------------------------------------------------

    builder = CVAutoDatasetBuilder(
        output_dir=tmp_path / "generated",
        model_path="yolo11n.pt",
        device="cpu",
        seed=42,
        checkpoint_interval=1,
    )

    build_report = builder.build(
        dataset_path=raw_dataset,
        confidence=0.10,
        val_ratio=0.33,
        test_ratio=0.33,
        project_name="training_integration_dataset",
        resume=False,
    )

    assert build_report["success"] is True
    assert build_report["successfully_annotated_images"] == 3
    assert build_report["failed_images"] == 0
    assert build_report["total_detections"] > 0

    data_yaml = Path(build_report["data_yaml"])

    assert data_yaml.is_file()

    print("\nReal YOLO dataset generated.")
    print("Dataset:", build_report["dataset_dir"])
    print("YAML:", data_yaml)

    # --------------------------------------------------
    # 3. Train actual YOLO11n on CPU
    # --------------------------------------------------

    trainer = CVModelTrainer(
        output_dir=tmp_path / "training_outputs",
        seed=42,
    )

    training_result = trainer.train(
        task="object_detection",
        dataset_path=str(data_yaml),
        model_name="yolo11n.pt",
        epochs=1,
        batch_size=1,
        image_size=160,
        device="cpu",
        workers=0,
        project_name="real_yolo_training",
    )

    print("\nReal YOLO training completed.")
    print("Training status:", training_result["status"])
    print("Best model:", training_result["best_model_path"])
    print("Last checkpoint:", training_result["last_checkpoint_path"])
    print("Elapsed:", training_result["elapsed_seconds"], "seconds")

    # --------------------------------------------------
    # 4. Verify training result
    # --------------------------------------------------

    assert training_result["task"] == "object_detection"
    assert training_result["status"] == "completed"
    assert training_result["model_name"] == "yolo11n.pt"
    assert training_result["num_classes"] == build_report["num_classes"]
    assert training_result["device"] == "cpu"
    assert training_result["elapsed_seconds"] >= 0

    # --------------------------------------------------
    # 5. Verify actual model checkpoints
    # --------------------------------------------------

    best_path = training_result["best_model_path"]
    last_path = training_result["last_checkpoint_path"]

    assert best_path is not None
    assert last_path is not None

    best_model = Path(best_path)
    last_model = Path(last_path)

    assert best_model.is_file()
    assert last_model.is_file()

    assert best_model.stat().st_size > 0
    assert last_model.stat().st_size > 0

    # --------------------------------------------------
    # 6. Verify training metadata
    # --------------------------------------------------

    save_dir = Path(training_result["save_directory"])
    metadata_path = save_dir / "training_results.json"

    assert metadata_path.is_file()

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["status"] == "completed"
    assert metadata["task"] == "object_detection"
    assert metadata["best_model_path"] == str(best_model)
    assert metadata["last_checkpoint_path"] == str(last_model)

    print("\nAll real YOLO training checks passed!")
