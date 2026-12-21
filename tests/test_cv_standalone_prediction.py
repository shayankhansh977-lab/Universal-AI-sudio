
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline
from cv_engine.model_exporter import CVModelExporter
from cv_engine.package_exporter import CVPackageExporter


def create_dataset(root: Path):
    classes = ["cats", "dogs"]

    for split in ["train", "val"]:
        for class_index, class_name in enumerate(classes):
            class_dir = root / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            image_count = 3 if split == "train" else 2

            for index in range(image_count):
                image = Image.new(
                    "RGB",
                    (96, 96),
                    color=(
                        50 + class_index * 150,
                        70 + index * 30,
                        100 + class_index * 50,
                    ),
                )

                image.save(class_dir / f"image_{index}.png")

    return root


def test_standalone_package_runs_real_classification_prediction(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    # --------------------------------------------------
    # 1. Create a real image classification dataset
    # --------------------------------------------------
    dataset = create_dataset(tmp_path / "dataset")

    sample_image = (
        dataset / "val" / "cats" / "image_0.png"
    )

    assert sample_image.is_file()

    # --------------------------------------------------
    # 2. Prepare the CV pipeline
    # --------------------------------------------------
    pipeline = CVPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(64, 64),
    )

    pipeline.load_dataset_directory(str(dataset))
    pipeline.analyze()
    pipeline.validate()
    pipeline.detect_task()
    pipeline.preprocess()
    pipeline.split(task="image_classification")
    pipeline.select_model(task="image_classification")

    # --------------------------------------------------
    # 3. Train a real PyTorch model
    # --------------------------------------------------
    training_result = pipeline.train_model(
        model_name="mobilenet_v3_small",
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        image_size=64,
        pretrained=False,
        workers=0,
    )

    assert training_result["status"] == "completed"

    checkpoint = Path(training_result["best_model_path"])

    assert checkpoint.is_file()

    # --------------------------------------------------
    # 4. Read class names from trained checkpoint
    # --------------------------------------------------
    import torch

    checkpoint_data = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    class_to_idx = checkpoint_data["class_to_idx"]

    class_names = [
        name
        for name, index in sorted(
            class_to_idx.items(),
            key=lambda item: item[1],
        )
    ]

    assert len(class_names) == 2

    # --------------------------------------------------
    # 5. Export the trained model
    # --------------------------------------------------
    model_exporter = CVModelExporter(
        output_dir=tmp_path / "model_exports"
    )

    model_export = model_exporter.export_best_model(
        training_result=training_result,
        model_name="standalone_test_classifier",
        task="image_classification",
        framework="pytorch",
        class_names=class_names,
        model_config={
            "architecture": "mobilenet_v3_small",
            "image_size": 64,
            "pretrained": False,
        },
    )

    assert model_export["success"] is True

    # --------------------------------------------------
    # 6. Create the portable ZIP package
    # --------------------------------------------------
    package_exporter = CVPackageExporter(
        output_dir=tmp_path / "packages"
    )

    package_result = package_exporter.create_package(
        export_dir=model_export["export_dir"],
        package_name="standalone_prediction_package",
        include_readme=True,
        include_prediction_script=True,
    )

    assert package_result["success"] is True

    zip_path = Path(package_result["zip_path"])

    assert zip_path.is_file()
    assert zip_path.stat().st_size > 0

    # --------------------------------------------------
    # 7. Extract the ZIP into a separate directory
    # --------------------------------------------------
    extraction_dir = tmp_path / "extracted_package"
    extraction_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as archive:
        assert archive.testzip() is None
        archive.extractall(extraction_dir)

    # Find the extracted package root.
    package_roots = [
        path
        for path in extraction_dir.iterdir()
        if path.is_dir()
    ]

    assert len(package_roots) == 1

    extracted_package = package_roots[0]

    prediction_script = extracted_package / "predict.py"
    packaged_model = extracted_package / "model"
    metadata_path = packaged_model / "model_metadata.json"

    assert prediction_script.is_file()
    assert metadata_path.is_file()

    # Confirm the model checkpoint was actually extracted.
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    model_file = metadata["model_file"]
    extracted_checkpoint = packaged_model / model_file

    assert extracted_checkpoint.is_file()

    # --------------------------------------------------
    # 8. Run the extracted standalone prediction script
    # --------------------------------------------------
    output_json = tmp_path / "standalone_prediction.json"

    command = [
        sys.executable,
        str(prediction_script),
        "--input",
        str(sample_image),
        "--output",
        str(output_json),
        "--top-k",
        "2",
        "--device",
        "cpu",
    ]

    result = subprocess.run(
        command,
        cwd=str(extracted_package),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    # Include subprocess output in assertion failure
    # to make debugging easier.
    assert result.returncode == 0, (
        "Standalone prediction script failed.\n\n"
        f"STDOUT:\n{result.stdout}\n\n"
        f"STDERR:\n{result.stderr}"
    )

    # --------------------------------------------------
    # 9. Verify actual prediction JSON
    # --------------------------------------------------
    assert output_json.is_file()

    prediction = json.loads(
        output_json.read_text(encoding="utf-8")
    )

    assert prediction["success"] is True
    assert prediction["task"] == "classification"
    assert prediction["framework"] == "pytorch"

    assert prediction["predicted_class"] in class_names

    assert isinstance(prediction["confidence"], float)
    assert 0.0 <= prediction["confidence"] <= 1.0

    assert len(prediction["predictions"]) == 2

    for item in prediction["predictions"]:
        assert item["class"] in class_names
        assert 0.0 <= item["confidence"] <= 1.0

    assert prediction["image_width"] == 96
    assert prediction["image_height"] == 96

    # --------------------------------------------------
    # 10. Verify standalone output
    # --------------------------------------------------
    assert "Classification Result" in result.stdout
    assert "Predicted class:" in result.stdout
    assert "JSON result saved:" in result.stdout

    print("\nStandalone package prediction successful!")
    print("Extracted package:", extracted_package)
    print("Predicted class:", prediction["predicted_class"])
    print("Confidence:", prediction["confidence"])
    print("Output JSON:", output_json)
