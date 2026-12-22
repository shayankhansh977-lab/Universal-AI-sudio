
from pathlib import Path
import shutil
import json
import math

import pytest

pytestmark = pytest.mark.integration


def test_real_yolo_detection_evaluation(tmp_path):
    """
    Real end-to-end detection evaluation:
    Raw images -> Auto annotation -> Dataset
    -> YOLO training -> best.pt -> Evaluation -> JSON report.
    """

    pytest.importorskip("ultralytics")
    pytest.importorskip("yaml")

    from ultralytics.utils import ASSETS

    from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder
    from cv_engine.model_trainer import CVModelTrainer
    from cv_engine.model_evaluator import CVModelEvaluator

    # --------------------------------------------------
    # 1. Prepare real images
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
    # 2. Generate actual YOLO annotations and dataset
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
        project_name="evaluation_dataset",
        resume=False,
    )

    assert build_report["success"] is True
    assert build_report["successfully_annotated_images"] == 3
    assert build_report["failed_images"] == 0

    data_yaml = Path(build_report["data_yaml"])
    assert data_yaml.is_file()

    # --------------------------------------------------
    # 3. Train a real YOLO11n model
    # --------------------------------------------------

    trainer = CVModelTrainer(
        output_dir=tmp_path / "training",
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
        project_name="evaluation_training",
    )

    assert training_result["status"] == "completed"

    best_model = Path(training_result["best_model_path"])

    assert best_model.is_file()
    assert best_model.stat().st_size > 0

    print("\nActual trained model:", best_model)

    # --------------------------------------------------
    # 4. Evaluate the actual best.pt model
    # --------------------------------------------------

    evaluator = CVModelEvaluator(
        output_dir=tmp_path / "evaluation_reports",
    )

    evaluation = evaluator.evaluate(
        task="object_detection",
        model_path=str(best_model),
        data_yaml=str(data_yaml),
        image_size=160,
        batch_size=1,
        device="cpu",
        workers=0,
        save_report=True,
    )

    print("\nReal YOLO evaluation completed!")
    print("Status:", evaluation["status"])
    print("Precision:", evaluation["precision"])
    print("Recall:", evaluation["recall"])
    print("mAP50:", evaluation["mAP50"])
    print("mAP50-95:", evaluation["mAP50_95"])
    print("Report:", evaluation["report_path"])

    # --------------------------------------------------
    # 5. Verify evaluation metrics
    # --------------------------------------------------

    assert evaluation["task"] == "object_detection"
    assert evaluation["status"] == "completed"

    assert Path(evaluation["model_path"]).resolve() == best_model.resolve()
    assert Path(evaluation["dataset_yaml"]).resolve() == data_yaml.resolve()

    for metric_name in (
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
    ):
        value = evaluation[metric_name]

        # Metrics can legitimately be None if unavailable.
        if value is not None:
            assert isinstance(value, (int, float))
            assert math.isfinite(value)
            assert 0 <= value <= 1

    assert isinstance(evaluation["validation_results"], dict)
    assert len(evaluation["validation_results"]) > 0

    # --------------------------------------------------
    # 6. Verify JSON evaluation report
    # --------------------------------------------------

    report_path = Path(evaluation["report_path"])

    assert report_path.is_file()
    assert report_path.stat().st_size > 0

    with report_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["task"] == "object_detection"
    assert saved_report["status"] == "completed"
    assert saved_report["mAP50"] == evaluation["mAP50"]
    assert saved_report["mAP50_95"] == evaluation["mAP50_95"]

    # --------------------------------------------------
    # 7. Verify evaluator internal state
    # --------------------------------------------------

    assert evaluator.status == "completed"
    assert evaluator.results["task"] == "object_detection"

    print("\nAll real detection evaluation checks passed!")
