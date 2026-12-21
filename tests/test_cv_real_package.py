
from pathlib import Path
import json
import zipfile
import py_compile

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline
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


def test_real_model_package_creation_and_verification(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    dataset = create_dataset(tmp_path / "dataset")

    pipeline = CVPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(64, 64),
    )

    # Prepare dataset.
    pipeline.load_dataset_directory(str(dataset))
    pipeline.analyze()
    pipeline.validate()
    pipeline.detect_task()
    pipeline.preprocess()
    pipeline.split(task="image_classification")
    pipeline.select_model(task="image_classification")

    # Actual model training.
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

    # Export trained model first.
    from cv_engine.model_exporter import CVModelExporter

    model_exporter = CVModelExporter(
        output_dir=tmp_path / "model_exports"
    )

    checkpoint = Path(training_result["best_model_path"])

    assert checkpoint.is_file()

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

    model_export = model_exporter.export_best_model(
        training_result=training_result,
        model_name="cats_dogs_classifier",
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

    # Create portable ZIP package.
    package_exporter = CVPackageExporter(
        output_dir=tmp_path / "packages"
    )

    package_result = package_exporter.create_package(
        export_dir=model_export["export_dir"],
        package_name="cats_dogs_package",
        include_readme=True,
        include_prediction_script=True,
    )

    assert package_result["success"] is True

    zip_path = Path(package_result["zip_path"])

    assert zip_path.is_file()
    assert zip_path.stat().st_size > 0

    # Verify ZIP package.
    verification = package_exporter.verify_package(zip_path)

    assert verification["valid"] is True
    assert verification["errors"] == []

    # Inspect actual ZIP contents.
    with zipfile.ZipFile(zip_path, "r") as archive:
        assert archive.testzip() is None

        names = archive.namelist()

        assert any(name.endswith("/model/model_metadata.json") for name in names)
        assert any(name.endswith("/requirements.txt") for name in names)
        assert any(name.endswith("/README.md") for name in names)
        assert any(name.endswith("/predict.py") for name in names)
        assert any(name.endswith("/package_info.json") for name in names)

        # Verify model checkpoint exists inside ZIP.
        model_name = checkpoint.name

        assert any(
            name.endswith(f"/model/{model_name}")
            for name in names
        )

        # Verify packaged metadata.
        metadata_name = next(
            name for name in names
            if name.endswith("/model/model_metadata.json")
        )

        metadata = json.loads(
            archive.read(metadata_name).decode("utf-8")
        )

        assert metadata["model_name"] == "cats_dogs_classifier"
        assert metadata["task"] == "classification"
        assert metadata["class_names"] == class_names

        # Verify package requirements.
        requirements_name = next(
            name for name in names
            if name.endswith("/requirements.txt")
        )

        requirements = archive.read(
            requirements_name
        ).decode("utf-8").splitlines()

        assert "torch" in requirements
        assert "numpy" in requirements
        assert "Pillow" in requirements

        # Verify prediction script syntax.
        prediction_script_name = next(
            name for name in names
            if name.endswith("/predict.py")
        )

        script_content = archive.read(
            prediction_script_name
        ).decode("utf-8")

    extracted_script = tmp_path / "extracted_predict.py"
    extracted_script.write_text(
        script_content,
        encoding="utf-8",
    )

    py_compile.compile(
        str(extracted_script),
        doraise=True,
    )

    # Verify package summary.
    summary = package_exporter.get_package_summary()

    assert summary["total_packages"] == 1
    assert summary["valid_packages"] == 1
    assert summary["invalid_packages"] == 0

    assert package_result["files_count"] >= 5
