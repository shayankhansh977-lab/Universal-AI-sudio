
import json
import zipfile
from pathlib import Path

import pytest

from cv_engine.model_exporter import CVModelExporter
from cv_engine.package_exporter import CVPackageExporter


@pytest.fixture
def setup_package(tmp_path):
    model = tmp_path / "best_model.pt"
    model.write_bytes(b"fake-model-weights")

    exporter = CVModelExporter(tmp_path / "exports")

    result = exporter.export_model(
        model_path=model,
        model_name="test_detector",
        task="object_detection",
        framework="ultralytics",
        metrics={"mAP50": 0.91},
        class_names=["person", "car"],
    )

    package_exporter = CVPackageExporter(tmp_path / "packages")

    return result, package_exporter


def test_create_package_success(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    assert result["success"] is True
    assert Path(result["zip_path"]).exists()


def test_package_contains_required_files(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    with zipfile.ZipFile(result["zip_path"]) as archive:
        names = archive.namelist()

    assert any(name.endswith("model/model_metadata.json") for name in names)
    assert any(name.endswith("requirements.txt") for name in names)
    assert any(name.endswith("README.md") for name in names)
    assert any(name.endswith("predict.py") for name in names)
    assert any(name.endswith("package_info.json") for name in names)


def test_package_contains_model_weights(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    with zipfile.ZipFile(result["zip_path"]) as archive:
        names = archive.namelist()

    assert any(name.endswith("model/best_model.pt") for name in names)


def test_package_verification(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    verification = package_exporter.verify_package(result["zip_path"])

    assert verification["valid"] is True
    assert verification["errors"] == []


def test_package_name_customization(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(
        export["export_dir"],
        package_name="my_custom_package",
    )

    assert result["package_name"] == "my_custom_package"
    assert Path(result["zip_path"]).name == "my_custom_package.zip"


def test_package_name_invalid(setup_package):
    export, package_exporter = setup_package

    with pytest.raises(ValueError):
        package_exporter.create_package(
            export["export_dir"],
            package_name="   ",
        )


def test_missing_export_directory(tmp_path):
    package_exporter = CVPackageExporter(tmp_path / "packages")

    with pytest.raises(FileNotFoundError):
        package_exporter.create_package(tmp_path / "missing")


def test_missing_metadata(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    package_exporter = CVPackageExporter(tmp_path / "packages")

    with pytest.raises(FileNotFoundError):
        package_exporter.create_package(export_dir)


def test_invalid_metadata_json(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    (export_dir / "model_metadata.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    package_exporter = CVPackageExporter(tmp_path / "packages")

    with pytest.raises(ValueError):
        package_exporter.create_package(export_dir)


def test_missing_model_artifact(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    metadata = {
        "model_name": "missing_model",
        "task": "classification",
        "framework": "pytorch",
        "model_file": "missing.pt",
    }

    (export_dir / "model_metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    package_exporter = CVPackageExporter(tmp_path / "packages")

    with pytest.raises(FileNotFoundError):
        package_exporter.create_package(export_dir)


def test_requirements_for_detection():
    requirements = CVPackageExporter._requirements_for({
        "task": "object_detection",
        "framework": "ultralytics",
    })

    assert "ultralytics" in requirements
    assert "opencv-python" in requirements
    assert "numpy" in requirements


def test_requirements_for_classification():
    requirements = CVPackageExporter._requirements_for({
        "task": "classification",
        "framework": "pytorch",
    })

    assert "torch" in requirements
    assert "Pillow" in requirements


def test_prediction_script_for_detection():
    script = CVPackageExporter._prediction_script({
        "task": "object_detection",
    })

    assert "from ultralytics import YOLO" in script
    assert "--input" in script
    assert "MODEL_FILE" in script


def test_prediction_script_for_classification():
    script = CVPackageExporter._prediction_script({
        "task": "classification",
    })

    assert "classification" in script.lower()
    assert "model_metadata.json" in script


def test_readme_generation():
    readme = CVPackageExporter._readme(
        {
            "model_name": "test_model",
            "task": "object_detection",
            "framework": "ultralytics",
            "version": "1.0.0",
        },
        ["numpy", "ultralytics"],
    )

    assert "# test_model" in readme
    assert "object_detection" in readme
    assert "pip install -r requirements.txt" in readme


def test_package_without_readme_or_script(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(
        export["export_dir"],
        include_readme=False,
        include_prediction_script=False,
    )

    with zipfile.ZipFile(result["zip_path"]) as archive:
        names = archive.namelist()

    assert not any(name.endswith("README.md") for name in names)
    assert not any(name.endswith("predict.py") for name in names)
    assert any(name.endswith("requirements.txt") for name in names)


def test_package_summary(setup_package):
    export, package_exporter = setup_package

    package_exporter.create_package(export["export_dir"])

    summary = package_exporter.get_package_summary()

    assert summary["total_packages"] == 1
    assert summary["valid_packages"] == 1
    assert summary["invalid_packages"] == 0


def test_invalid_zip_verification(tmp_path):
    package_exporter = CVPackageExporter(tmp_path / "packages")

    invalid_zip = tmp_path / "invalid.zip"
    invalid_zip.write_text("not a zip file")

    result = package_exporter.verify_package(invalid_zip)

    assert result["valid"] is False
    assert "File is not a valid ZIP archive." in result["errors"]


def test_missing_zip_verification(tmp_path):
    package_exporter = CVPackageExporter(tmp_path / "packages")

    result = package_exporter.verify_package(
        tmp_path / "missing.zip"
    )

    assert result["valid"] is False


def test_package_contains_correct_metadata(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    with zipfile.ZipFile(result["zip_path"]) as archive:
        metadata_name = next(
            name for name in archive.namelist()
            if name.endswith("model/model_metadata.json")
        )

        metadata = json.loads(archive.read(metadata_name))

    assert metadata["model_name"] == "test_detector"
    assert metadata["task"] == "object_detection"
    assert metadata["metrics"]["mAP50"] == 0.91


def test_package_info_contains_file_list(setup_package):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    with zipfile.ZipFile(result["zip_path"]) as archive:
        info_name = next(
            name for name in archive.namelist()
            if name.endswith("package_info.json")
        )

        info = json.loads(archive.read(info_name))

    assert info["package_name"] == result["package_name"]
    assert "requirements.txt" in info["files"]
    assert "model/model_metadata.json" in info["files"]


def test_package_can_be_extracted(setup_package, tmp_path):
    export, package_exporter = setup_package

    result = package_exporter.create_package(export["export_dir"])

    extract_dir = tmp_path / "extracted"

    with zipfile.ZipFile(result["zip_path"]) as archive:
        archive.extractall(extract_dir)

    extracted_files = list(extract_dir.rglob("*"))

    assert any(path.name == "predict.py" for path in extracted_files)
    assert any(path.name == "best_model.pt" for path in extracted_files)
