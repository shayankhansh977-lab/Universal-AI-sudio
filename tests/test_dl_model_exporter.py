
import json
import zipfile
import ast

import numpy as np
import pytest
import tensorflow as tf

from sklearn.preprocessing import StandardScaler, LabelEncoder

from dl_engine.model_exporter import (
    ModelExporter,
    ModelExportError,
    export_model,
)


# =========================================================
# FIXTURES
# =========================================================

@pytest.fixture
def sample_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


@pytest.fixture
def sample_preprocessor():
    scaler = StandardScaler()
    scaler.fit(
        np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])
    )
    return scaler


@pytest.fixture
def sample_encoder():
    encoder = LabelEncoder()
    encoder.fit(["cat", "dog"])
    return encoder


@pytest.fixture
def exporter(tmp_path):
    return ModelExporter(
        output_dir=str(tmp_path / "exported_model")
    )


@pytest.fixture
def basic_export(exporter, sample_model):
    return exporter.export(
        model=sample_model,
        task_type="binary_classification",
        model_type="tabular",
        model_name="Test ANN Model",
        feature_columns=[
            "age",
            "salary",
            "experience",
            "score",
        ],
        create_zip=True,
    )


# =========================================================
# INITIALIZATION TESTS
# =========================================================

def test_exporter_initialization(tmp_path):
    exporter = ModelExporter(
        output_dir=str(tmp_path / "models")
    )

    assert isinstance(exporter, ModelExporter)
    assert exporter.output_dir == tmp_path / "models"


def test_exporter_default_directory():
    from pathlib import Path

    exporter = ModelExporter()

    assert exporter.output_dir == Path("dl_model_export")


def test_format_version_exists():
    assert ModelExporter.FORMAT_VERSION == "1.0"


# =========================================================
# JSON SERIALIZATION TESTS
# =========================================================

def test_make_json_safe_numpy_integer():
    result = ModelExporter._make_json_safe(np.int64(10))

    assert result == 10
    assert isinstance(result, int)


def test_make_json_safe_numpy_float():
    result = ModelExporter._make_json_safe(np.float32(2.5))

    assert result == pytest.approx(2.5)


def test_make_json_safe_numpy_array():
    result = ModelExporter._make_json_safe(
        np.array([1, 2, 3])
    )

    assert result == [1, 2, 3]


def test_make_json_safe_nested_dictionary():
    data = {
        "accuracy": np.float32(0.95),
        "samples": np.int64(100),
        "values": np.array([1, 2, 3]),
    }

    result = ModelExporter._make_json_safe(data)

    assert result["accuracy"] == pytest.approx(0.95)
    assert result["samples"] == 100
    assert result["values"] == [1, 2, 3]


def test_make_json_safe_non_finite_float():
    result = ModelExporter._make_json_safe(float("nan"))

    assert result is None


def test_make_json_safe_path(tmp_path):
    path = tmp_path / "model.keras"

    result = ModelExporter._make_json_safe(path)

    assert result == str(path)


# =========================================================
# MODEL VALIDATION TESTS
# =========================================================

def test_validate_model_accepts_keras_model(sample_model):
    ModelExporter._validate_model(sample_model)


def test_validate_model_rejects_none():
    with pytest.raises(ModelExportError):
        ModelExporter._validate_model(None)


def test_validate_model_rejects_invalid_object():
    with pytest.raises(ModelExportError):
        ModelExporter._validate_model(object())


def test_normalize_task_classification():
    result = ModelExporter._normalize_task("classification")

    assert result == "binary_classification"


def test_normalize_task_multiclass():
    result = ModelExporter._normalize_task("multiclass")

    assert result == "multiclass_classification"


def test_normalize_task_regression():
    result = ModelExporter._normalize_task("regression")

    assert result == "regression"


def test_normalize_task_rejects_invalid():
    with pytest.raises(ModelExportError):
        ModelExporter._normalize_task("unknown_task")


def test_normalize_model_type_ann():
    assert ModelExporter._normalize_model_type("ann") == "tabular"


def test_normalize_model_type_cnn():
    assert ModelExporter._normalize_model_type("cnn") == "image"


def test_normalize_model_type_transfer_learning():
    assert (
        ModelExporter._normalize_model_type("transfer_learning")
        == "image"
    )


def test_normalize_model_type_rejects_invalid():
    with pytest.raises(ModelExportError):
        ModelExporter._normalize_model_type("unknown")


# =========================================================
# REQUIREMENTS AND SCRIPT TESTS
# =========================================================

def test_prediction_script_is_valid_python(exporter, tmp_path):
    path = exporter._export_prediction_script(tmp_path)

    assert path.exists()
    assert path.name == "predict.py"

    source = path.read_text(encoding="utf-8")

    ast.parse(source)


def test_requirements_file_creation(exporter, tmp_path):
    path = exporter._export_requirements(tmp_path)

    assert path.exists()

    requirements = path.read_text(encoding="utf-8")

    assert "tensorflow" in requirements
    assert "numpy" in requirements
    assert "pandas" in requirements
    assert "joblib" in requirements


def test_requirements_include_additional_packages(exporter, tmp_path):
    path = exporter._export_requirements(
        tmp_path,
        additional_requirements=[
            "streamlit>=1.30",
            "opencv-python>=4.8",
        ],
    )

    requirements = path.read_text(encoding="utf-8")

    assert "streamlit>=1.30" in requirements
    assert "opencv-python>=4.8" in requirements


def test_requirements_do_not_duplicate_entries(exporter, tmp_path):
    path = exporter._export_requirements(
        tmp_path,
        additional_requirements=["numpy>=1.24"],
    )

    lines = path.read_text(encoding="utf-8").splitlines()

    assert lines.count("numpy>=1.24") == 1


def test_requirements_reject_non_string(exporter, tmp_path):
    with pytest.raises(ModelExportError):
        exporter._export_requirements(
            tmp_path,
            additional_requirements=[123],
        )


def test_requirements_reject_newline(exporter, tmp_path):
    with pytest.raises(ModelExportError):
        exporter._export_requirements(
            tmp_path,
            additional_requirements=[
                "numpy\nmalicious-package"
            ],
        )


# =========================================================
# PREPROCESSOR EXPORT TESTS
# =========================================================

def test_export_preprocessors(
    exporter,
    tmp_path,
    sample_preprocessor,
    sample_encoder,
):
    path = exporter._export_preprocessors(
        tmp_path,
        preprocessor=sample_preprocessor,
        target_encoder=sample_encoder,
    )

    assert path is not None
    assert path.exists()
    assert path.name == "preprocessors.joblib"


def test_export_only_preprocessor(
    exporter,
    tmp_path,
    sample_preprocessor,
):
    path = exporter._export_preprocessors(
        tmp_path,
        preprocessor=sample_preprocessor,
    )

    assert path.exists()


def test_export_only_target_encoder(
    exporter,
    tmp_path,
    sample_encoder,
):
    path = exporter._export_preprocessors(
        tmp_path,
        target_encoder=sample_encoder,
    )

    assert path.exists()


def test_export_preprocessors_returns_none_when_empty(
    exporter,
    tmp_path,
):
    result = exporter._export_preprocessors(
        tmp_path,
        preprocessor=None,
        target_encoder=None,
    )

    assert result is None


# =========================================================
# BASIC EXPORT TESTS
# =========================================================

def test_complete_model_export(basic_export):
    assert basic_export["success"] is True

    assert basic_export["model_path"].endswith("model.keras")
    assert basic_export["metadata_path"].endswith("metadata.json")
    assert basic_export["zip_path"].endswith(".zip")


def test_model_file_is_created(basic_export):
    from pathlib import Path

    model_path = Path(basic_export["model_path"])

    assert model_path.exists()
    assert model_path.stat().st_size > 0


def test_metadata_file_contents(basic_export):
    with open(
        basic_export["metadata_path"],
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    assert metadata["model_name"] == "Test ANN Model"
    assert metadata["model_type"] == "tabular"
    assert metadata["task_type"] == "binary_classification"
    assert metadata["model_file"] == "model.keras"


def test_metadata_contains_feature_columns(basic_export):
    with open(
        basic_export["metadata_path"],
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    assert metadata["feature_columns"] == [
        "age",
        "salary",
        "experience",
        "score",
    ]


def test_training_config_export(exporter, sample_model):
    result = exporter.export(
        model=sample_model,
        task_type="regression",
        training_config={
            "epochs": 20,
            "batch_size": 32,
            "optimizer": "adam",
        },
        create_zip=False,
    )

    with open(
        result["training_config_path"],
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)

    assert config["epochs"] == 20
    assert config["batch_size"] == 32
    assert config["optimizer"] == "adam"


def test_evaluation_report_export(exporter, sample_model):
    report = {
        "accuracy": np.float32(0.95),
        "loss": np.float32(0.12),
        "samples": np.int64(100),
    }

    result = exporter.export(
        model=sample_model,
        task_type="binary_classification",
        evaluation_report=report,
        create_zip=False,
    )

    with open(
        result["evaluation_report_path"],
        "r",
        encoding="utf-8",
    ) as file:
        exported_report = json.load(file)

    assert exported_report["accuracy"] == pytest.approx(0.95)
    assert exported_report["samples"] == 100


# =========================================================
# COMPLETE ARTIFACT TESTS
# =========================================================

def test_export_with_preprocessors(
    exporter,
    sample_model,
    sample_preprocessor,
    sample_encoder,
):
    result = exporter.export(
        model=sample_model,
        task_type="binary_classification",
        preprocessor=sample_preprocessor,
        target_encoder=sample_encoder,
        create_zip=False,
    )

    assert result["preprocessor_path"] is not None
    assert result["preprocessor_path"].endswith(
        "preprocessors.joblib"
    )


def test_export_without_preprocessors(exporter, sample_model):
    result = exporter.export(
        model=sample_model,
        task_type="regression",
        create_zip=False,
    )

    assert result["preprocessor_path"] is None


def test_export_with_additional_metadata(exporter, sample_model):
    result = exporter.export(
        model=sample_model,
        task_type="binary_classification",
        additional_metadata={
            "project": "Universal AI Studio",
            "version": "1.0",
        },
        create_zip=False,
    )

    metadata = result["metadata"]

    assert (
        metadata["additional_metadata"]["project"]
        == "Universal AI Studio"
    )


def test_export_image_model_with_rectangular_size(
    exporter,
    sample_model,
):
    result = exporter.export(
        model=sample_model,
        task_type="multiclass_classification",
        model_type="cnn",
        image_size=(128, 192),
        class_names=["cat", "dog", "bird"],
        create_zip=False,
    )

    assert result["metadata"]["model_type"] == "image"
    assert result["metadata"]["image_size"] == [128, 192]
    assert result["metadata"]["class_names"] == [
        "cat",
        "dog",
        "bird",
    ]


def test_export_threshold(basic_export):
    assert basic_export["metadata"]["threshold"] == 0.5


# =========================================================
# ZIP PACKAGE TESTS
# =========================================================

def test_zip_package_created(basic_export):
    zip_path = basic_export["zip_path"]

    assert zip_path is not None

    with zipfile.ZipFile(zip_path, "r") as archive:
        assert archive.testzip() is None


def test_zip_contains_required_files(basic_export):
    with zipfile.ZipFile(
        basic_export["zip_path"],
        "r",
    ) as archive:
        files = archive.namelist()

    required_files = [
        "model.keras",
        "metadata.json",
        "training_config.json",
        "evaluation_report.json",
        "predict.py",
        "requirements.txt",
    ]

    for required in required_files:
        assert required in files


def test_zip_contains_preprocessors(
    exporter,
    sample_model,
    sample_preprocessor,
):
    result = exporter.export(
        model=sample_model,
        task_type="regression",
        preprocessor=sample_preprocessor,
        create_zip=True,
    )

    with zipfile.ZipFile(
        result["zip_path"],
        "r",
    ) as archive:
        assert "preprocessors.joblib" in archive.namelist()


def test_export_without_zip(exporter, sample_model):
    result = exporter.export(
        model=sample_model,
        task_type="regression",
        create_zip=False,
    )

    assert result["success"] is True
    assert result["zip_path"] is None


def test_custom_zip_path(exporter, sample_model, tmp_path):
    custom_path = tmp_path / "custom_package.zip"

    result = exporter.export(
        model=sample_model,
        task_type="regression",
        zip_path=str(custom_path),
    )

    assert result["zip_path"] == str(custom_path.resolve())
    assert custom_path.exists()


# =========================================================
# EXPORT VERIFICATION TESTS
# =========================================================

def test_verify_export_success(basic_export):
    result = ModelExporter.verify_export(
        basic_export["export_directory"]
    )

    assert result["valid"] is True
    assert result["missing_files"] == []
    assert result["model_type"] == "tabular"


def test_verify_export_detects_missing_directory(tmp_path):
    with pytest.raises(ModelExportError):
        ModelExporter.verify_export(
            str(tmp_path / "does_not_exist")
        )


def test_verify_export_detects_missing_files(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    result = ModelExporter.verify_export(str(empty_dir))

    assert result["valid"] is False
    assert "model.keras" in result["missing_files"]


def test_verify_export_detects_invalid_metadata(tmp_path):
    export_dir = tmp_path / "invalid_export"
    export_dir.mkdir()

    for filename in [
        "model.keras",
        "training_config.json",
        "evaluation_report.json",
        "predict.py",
        "requirements.txt",
    ]:
        (export_dir / filename).write_text(
            "placeholder",
            encoding="utf-8",
        )

    (export_dir / "metadata.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    result = ModelExporter.verify_export(str(export_dir))

    assert result["valid"] is False
    assert "error" in result


# =========================================================
# INPUT VALIDATION TESTS
# =========================================================

def test_export_rejects_invalid_model(exporter):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=None,
            task_type="regression",
        )


def test_export_rejects_invalid_task(exporter, sample_model):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="unknown",
        )


def test_export_rejects_invalid_model_type(
    exporter,
    sample_model,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="regression",
            model_type="unknown",
        )


def test_export_rejects_empty_model_name(
    exporter,
    sample_model,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="regression",
            model_name="",
        )


def test_export_rejects_invalid_threshold(
    exporter,
    sample_model,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="binary_classification",
            threshold=2.0,
        )


def test_export_rejects_boolean_threshold(
    exporter,
    sample_model,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="binary_classification",
            threshold=True,
        )


@pytest.mark.parametrize(
    "image_size",
    [
        0,
        -10,
        (128,),
        (128, 0),
        (128, -64),
        (True, 128),
        "224",
    ],
)
def test_export_rejects_invalid_image_size(
    exporter,
    sample_model,
    image_size,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="binary_classification",
            model_type="image",
            image_size=image_size,
            create_zip=False,
        )


def test_export_rejects_invalid_feature_columns(
    exporter,
    sample_model,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="regression",
            feature_columns="age,salary",
        )


def test_export_rejects_invalid_additional_metadata(
    exporter,
    sample_model,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="regression",
            additional_metadata=["invalid"],
        )


def test_export_rejects_zip_inside_export_directory(
    exporter,
    sample_model,
    tmp_path,
):
    with pytest.raises(ModelExportError):
        exporter.export(
            model=sample_model,
            task_type="regression",
            zip_path=str(
                tmp_path / "exported_model" / "inside.zip"
            ),
        )


# =========================================================
# CONVENIENCE FUNCTION TEST
# =========================================================

def test_export_model_helper(sample_model, tmp_path):
    result = export_model(
        model=sample_model,
        output_dir=str(tmp_path / "helper_export"),
        task_type="regression",
        create_zip=False,
    )

    assert result["success"] is True
    assert result["model_path"].endswith("model.keras")


# =========================================================
# PREDICTION SCRIPT CONTENT TESTS
# =========================================================

def test_prediction_script_contains_tabular_prediction(
    exporter,
    tmp_path,
):
    path = exporter._export_prediction_script(tmp_path)

    source = path.read_text(encoding="utf-8")

    assert "predict_tabular" in source
    assert "predict_images" in source
    assert "load_model" in source


def test_prediction_script_contains_cli_arguments(
    exporter,
    tmp_path,
):
    path = exporter._export_prediction_script(tmp_path)

    source = path.read_text(encoding="utf-8")

    assert "--input" in source
    assert "--output" in source
    assert "argparse" in source


def test_prediction_script_mentions_trusted_artifacts(
    exporter,
    tmp_path,
):
    path = exporter._export_prediction_script(tmp_path)

    source = path.read_text(encoding="utf-8")

    assert "trusted sources" in source
    assert "joblib.load" in source
