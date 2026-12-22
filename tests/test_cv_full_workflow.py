
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


@pytest.mark.integration
def test_complete_real_cv_workflow(tmp_path):
    import ultralytics

    from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder
    from cv_engine.model_trainer import CVModelTrainer
    from cv_engine.model_evaluator import CVModelEvaluator
    from cv_engine.model_exporter import CVModelExporter
    from cv_engine.package_exporter import CVPackageExporter

    # --------------------------------------------------
    # 1. Prepare raw unlabeled dataset
    # --------------------------------------------------
    sample_dir = Path(ultralytics.__file__).parent / "assets"

    source_images = [
        sample_dir / "bus.jpg",
        sample_dir / "zidane.jpg",
    ]

    for image_path in source_images:
        assert image_path.exists(), f"Missing sample image: {image_path}"

    raw_dir = tmp_path / "raw_dataset"
    raw_dir.mkdir()

    shutil.copy2(source_images[0], raw_dir / "bus_1.jpg")
    shutil.copy2(source_images[0], raw_dir / "bus_2.jpg")
    shutil.copy2(source_images[1], raw_dir / "zidane_1.jpg")

    raw_images = list(raw_dir.glob("*.jpg"))
    assert len(raw_images) == 3

    # --------------------------------------------------
    # 2. Automatic annotation and dataset preparation
    # --------------------------------------------------
    builder = CVAutoDatasetBuilder(
        output_dir=tmp_path / "generated_datasets",
        model_path="yolo11n.pt",
        device="cpu",
        seed=42,
    )

    dataset_result = builder.build(
        dataset_path=raw_dir,
        confidence=0.10,
        val_ratio=0.33,
        test_ratio=0.33,
        project_name="full_workflow_dataset",
    )

    dataset_dir = Path(dataset_result["dataset_dir"])
    data_yaml = dataset_dir / "data.yaml"
    report_path = dataset_dir / "dataset_report.json"

    assert dataset_dir.exists()
    assert data_yaml.exists()
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert isinstance(report, dict)
    assert report

    # --------------------------------------------------
    # 3. Real YOLO model training
    # --------------------------------------------------
    trainer = CVModelTrainer(
        output_dir=tmp_path / "training",
        seed=42,
    )

    training_result = trainer.train_detection(
        data_yaml=data_yaml,
        model_name="yolo11n.pt",
        epochs=1,
        batch_size=1,
        image_size=160,
        device="cpu",
        workers=0,
        project_name="full_workflow_training",
    )

    assert training_result["status"] in {"completed", "success"}

    best_model = Path(training_result["best_model_path"])

    assert best_model.is_file()
    assert best_model.stat().st_size > 0

    # --------------------------------------------------
    # 4. Real model evaluation
    # --------------------------------------------------
    evaluator = CVModelEvaluator(
        output_dir=tmp_path / "evaluation",
    )

    evaluation_result = evaluator.evaluate_detection(
        model_path=best_model,
        data_yaml=data_yaml,
        image_size=160,
        batch_size=1,
        device="cpu",
        workers=0,
        save_report=True,
    )

    assert isinstance(evaluation_result, dict)
    assert evaluation_result

    # --------------------------------------------------
    # 5. Export trained model
    # --------------------------------------------------
    exporter = CVModelExporter(
        output_dir=tmp_path / "exports",
    )

    export_result = exporter.export_model(
        model_path=best_model,
        model_name="full_workflow_model",
        task="object_detection",
        framework="ultralytics",
        metrics=evaluation_result,
        model_config={
            "architecture": "YOLO11n",
            "epochs": 1,
            "image_size": 160,
            "device": "cpu",
        },
        description="Complete CV workflow integration test",
    )

    assert export_result["success"]

    export_dir = Path(export_result["export_dir"])
    metadata_path = export_dir / "model_metadata.json"

    assert metadata_path.is_file()

    verification = exporter.verify_export(export_dir)
    assert verification.get("valid") is True

    # --------------------------------------------------
    # 6. Create portable ZIP package
    # --------------------------------------------------
    package_exporter = CVPackageExporter(
        output_dir=tmp_path / "packages",
    )

    package_result = package_exporter.create_package(
        export_dir=export_dir,
        package_name="full_workflow_package",
        include_readme=True,
        include_prediction_script=True,
    )

    assert package_result["success"]

    zip_path = Path(package_result["zip_path"])

    assert zip_path.is_file()
    assert zip_path.stat().st_size > 0

    package_verification = package_exporter.verify_package(zip_path)
    assert package_verification["valid"] is True

    # --------------------------------------------------
    # 7. Extract standalone package
    # --------------------------------------------------
    extracted_dir = tmp_path / "standalone_extracted"
    extracted_dir.mkdir()

    with zipfile.ZipFile(zip_path, "r") as archive:
        assert archive.testzip() is None
        archive.extractall(extracted_dir)

    predict_scripts = list(extracted_dir.rglob("predict.py"))

    assert predict_scripts, "Standalone predict.py not found"

    predict_script = predict_scripts[0]
    assert predict_script.is_file()

    # --------------------------------------------------
    # 8. Run standalone prediction
    # --------------------------------------------------
    output_dir = tmp_path / "standalone_prediction"
    output_dir.mkdir()

    command = [
        sys.executable,
        str(predict_script),
        "--input",
        str(raw_dir / "bus_1.jpg"),
        "--output",
        str(output_dir),
        "--confidence",
        "0.10",
        "--image-size",
        "160",
        "--device",
        "cpu",
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(predict_script.parent),
    )

    assert process.returncode == 0, (
        f"Standalone prediction failed!\n"
        f"STDOUT:\n{process.stdout}\n"
        f"STDERR:\n{process.stderr}"
    )

    # Locate actual prediction image
    prediction_files = [
        path
        for path in output_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    assert prediction_files, (
        f"No prediction image generated!\n"
        f"Output directory: {output_dir}\n"
        f"STDOUT:\n{process.stdout}\n"
        f"STDERR:\n{process.stderr}"
    )

    valid_predictions = [
        path for path in prediction_files
        if path.stat().st_size > 0
    ]

    assert valid_predictions, "Prediction images are empty"

    # --------------------------------------------------
    # 9. Final workflow verification
    # --------------------------------------------------
    print("\n========================================")
    print("COMPLETE CV WORKFLOW SUCCESSFUL!")
    print("========================================")
    print(f"Raw images: {len(raw_images)}")
    print(f"Dataset: {dataset_dir}")
    print(f"Trained model: {best_model}")
    print(f"Evaluation: Successful")
    print(f"Export: {export_dir}")
    print(f"Package: {zip_path}")
    print(f"Prediction images: {len(valid_predictions)}")
    print(f"Prediction directory: {output_dir}")
    print("========================================")

    assert best_model.exists()
    assert zip_path.exists()
    assert valid_predictions
