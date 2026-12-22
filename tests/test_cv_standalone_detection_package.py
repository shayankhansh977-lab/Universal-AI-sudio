
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml
import pytest
from ultralytics import YOLO

from cv_engine.model_exporter import CVModelExporter
from cv_engine.package_exporter import CVPackageExporter


@pytest.mark.integration
def test_standalone_detection_package_prediction(tmp_path):
    """Train, export, package, extract and run standalone YOLO prediction."""

    # --------------------------------------------------
    # 1. Create a small YOLO dataset
    # --------------------------------------------------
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

    validation_images = []

    for split, count in (("train", 3), ("val", 2)):
        for index in range(count):
            image = np.zeros((160, 160, 3), dtype=np.uint8)

            x1 = 30 + index * 5
            y1 = 35
            x2 = 115 + index * 5
            y2 = 125

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                -1,
            )

            image_path = (
                dataset_dir
                / "images"
                / split
                / f"sample_{index}.jpg"
            )

            assert cv2.imwrite(str(image_path), image)

            x_center = ((x1 + x2) / 2) / 160
            y_center = ((y1 + y2) / 2) / 160
            width = (x2 - x1) / 160
            height = (y2 - y1) / 160

            label_path = (
                dataset_dir
                / "labels"
                / split
                / f"sample_{index}.txt"
            )

            label_path.write_text(
                f"0 {x_center} {y_center} {width} {height}\n",
                encoding="utf-8",
            )

            if split == "val":
                validation_images.append(image_path)

    data_yaml = dataset_dir / "data.yaml"

    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": ["custom_object"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------
    # 2. Train actual YOLO model on CPU
    # --------------------------------------------------
    training_model = YOLO("yolo11n.pt")

    training_result = training_model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=160,
        batch=1,
        device="cpu",
        workers=0,
        project=str(tmp_path / "training"),
        name="standalone_detection",
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    best_model_path = (
        Path(training_result.save_dir)
        / "weights"
        / "best.pt"
    )

    assert best_model_path.exists()
    assert best_model_path.stat().st_size > 0

    # --------------------------------------------------
    # 3. Export trained model
    # --------------------------------------------------
    model_exporter = CVModelExporter(
        output_dir=tmp_path / "exports"
    )

    export_result = model_exporter.export_model(
        model_path=best_model_path,
        model_name="standalone_detection_model",
        task="object_detection",
        framework="ultralytics",
        class_names=["custom_object"],
        model_config={
            "architecture": "YOLO11n",
            "image_size": 160,
            "epochs": 1,
            "device": "cpu",
        },
        description="Standalone detection integration test",
    )

    assert export_result["success"] is True

    export_dir = Path(export_result["export_dir"])

    assert model_exporter.verify_export(export_dir)["valid"]

    # --------------------------------------------------
    # 4. Build portable ZIP package
    # --------------------------------------------------
    package_exporter = CVPackageExporter(
        output_dir=tmp_path / "packages"
    )

    package_result = package_exporter.create_package(
        export_dir=export_dir,
        package_name="standalone_detection_package",
        include_readme=True,
        include_prediction_script=True,
    )

    assert package_result["success"] is True

    zip_path = Path(package_result["zip_path"])

    assert zip_path.exists()
    assert zip_path.stat().st_size > 0
    assert package_result["verification"]["valid"] is True

    # --------------------------------------------------
    # 5. Extract ZIP into independent directory
    # --------------------------------------------------
    extraction_dir = tmp_path / "independent_extraction"
    extraction_dir.mkdir()

    with zipfile.ZipFile(zip_path, "r") as archive:
        assert archive.testzip() is None

        # Prevent path traversal during extraction.
        root = extraction_dir.resolve()

        for member in archive.infolist():
            destination = (extraction_dir / member.filename).resolve()
            destination.relative_to(root)

        archive.extractall(extraction_dir)

    extracted_package = (
        extraction_dir / "standalone_detection_package"
    )

    assert extracted_package.exists()

    predict_script = extracted_package / "predict.py"
    extracted_model = (
        extracted_package
        / "model"
        / best_model_path.name
    )

    assert predict_script.exists()
    assert extracted_model.exists()
    assert (
        extracted_package / "requirements.txt"
    ).exists()

    # --------------------------------------------------
    # 6. Compile standalone prediction script
    # --------------------------------------------------
    compile_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "py_compile",
            str(predict_script),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert compile_result.returncode == 0, (
        compile_result.stdout + compile_result.stderr
    )

    # --------------------------------------------------
    # 7. Run standalone prediction in extracted folder
    # --------------------------------------------------
    input_image = validation_images[0]
    output_dir = tmp_path / "standalone_prediction_output"

    prediction_result = subprocess.run(
        [
            sys.executable,
            str(predict_script),
            "--input",
            str(input_image),
            "--output",
            str(output_dir),
            "--confidence",
            "0.10",
            "--image-size",
            "160",
            "--device",
            "cpu",
        ],
        cwd=str(extracted_package),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert prediction_result.returncode == 0, (
        prediction_result.stdout + "\n" +
        prediction_result.stderr
    )

    assert "Processed input:" in prediction_result.stdout
    assert "Prediction results:" in prediction_result.stdout

    # --------------------------------------------------
    # 8. Verify actual prediction output
    # --------------------------------------------------
    prediction_output = output_dir / "results"

    assert prediction_output.exists()

    generated_images = [
        path
        for path in prediction_output.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    assert generated_images, (
        "Standalone prediction did not save an output image."
    )

    # --------------------------------------------------
    # 9. Verify package summary
    # --------------------------------------------------
    package_summary = package_exporter.get_package_summary()

    assert package_summary["total_packages"] == 1
    assert package_summary["valid_packages"] == 1

    print("\nStandalone detection package successful!")
    print("ZIP:", zip_path)
    print("Extracted model:", extracted_model)
    print("Standalone script executed successfully!")
    print("Prediction output:", generated_images[0])
    print("Package verification:", package_result["verification"])
