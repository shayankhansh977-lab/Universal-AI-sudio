
"""
Universal AI Studio - Deep Learning Model Exporter

Features:
- Export trained TensorFlow/Keras models (.keras)
- Export fitted preprocessing objects
- Export target encoders
- Save model metadata and training configuration
- Save evaluation reports
- Generate a standalone prediction script
- Generate requirements.txt
- Create a complete ZIP deployment package
- JSON serialization for NumPy and Python objects
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np


class ModelExportError(Exception):
    """Raised when model export fails."""


class ModelExporter:
    """Export trained Deep Learning models and deployment artifacts."""

    FORMAT_VERSION = "1.0"

    DEFAULT_REQUIREMENTS = [
        "tensorflow>=2.15",
        "numpy>=1.24",
        "pandas>=2.0",
        "Pillow>=10.0",
        "joblib>=1.3",
        "scikit-learn>=1.3",
    ]

    PREDICTION_SCRIPT = r'''
"""
Universal AI Studio - Standalone Deep Learning Predictor

IMPORTANT:
Only load model and preprocessing artifacts from trusted sources.
Joblib files can execute arbitrary code when loaded.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.keras"
METADATA_PATH = BASE_DIR / "metadata.json"
PREPROCESSOR_PATH = BASE_DIR / "preprocessors.joblib"


def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.keras was not found.")

    return tf.keras.models.load_model(MODEL_PATH)


def load_preprocessors():
    if not PREPROCESSOR_PATH.exists():
        return {}

    return joblib.load(PREPROCESSOR_PATH)


def decode_predictions(encoded, artifacts, metadata):
    encoder = artifacts.get("target_encoder")

    if encoder is not None:
        return encoder.inverse_transform(
            np.asarray(encoded, dtype=int)
        ).tolist()

    class_names = metadata.get("class_names")

    if class_names:
        return [
            class_names[int(index)]
            for index in encoded
        ]

    return np.asarray(encoded).tolist()


def predict_tabular(data, model, metadata, artifacts):
    if isinstance(data, (str, Path)):
        path = Path(data)

        if path.suffix.lower() == ".csv":
            data = pd.read_csv(path)
        elif path.suffix.lower() in (".xlsx", ".xls"):
            data = pd.read_excel(path)
        else:
            raise ValueError("Input must be CSV or Excel.")

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    feature_columns = metadata.get("feature_columns")

    if feature_columns:
        missing = [
            column for column in feature_columns
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        data = data[feature_columns]

    preprocessor = artifacts.get("preprocessor")

    if preprocessor is not None:
        data = preprocessor.transform(data)

    elif not all(
        pd.api.types.is_numeric_dtype(data[column])
        for column in data.columns
    ):
        raise ValueError(
            "Non-numeric features require a fitted preprocessor."
        )

    if hasattr(data, "toarray"):
        data = data.toarray()

    features = np.asarray(data, dtype=np.float32)

    if features.ndim == 1:
        features = features.reshape(1, -1)

    if not np.all(np.isfinite(features)):
        raise ValueError("Input contains NaN or infinite values.")

    raw = np.asarray(
        model.predict(features, verbose=0)
    )

    task = metadata.get("task_type", "binary_classification")

    if task == "regression":
        predictions = (
            raw[:, 0].tolist()
            if raw.ndim == 2 and raw.shape[1] == 1
            else raw.tolist()
        )

        return {
            "task_type": task,
            "predictions": predictions,
        }

    if task == "binary_classification":
        if raw.ndim == 1:
            positive = raw
        elif raw.shape[1] == 1:
            positive = raw[:, 0]
        elif raw.shape[1] == 2:
            positive = raw[:, 1]
        else:
            raise ValueError("Invalid binary model output.")

        threshold = float(metadata.get("threshold", 0.5))
        encoded = (positive >= threshold).astype(int)

        probabilities = np.column_stack(
            [1 - positive, positive]
        )

        return {
            "task_type": task,
            "predictions": decode_predictions(
                encoded, artifacts, metadata
            ),
            "probabilities": probabilities.tolist(),
            "confidence": np.max(
                probabilities, axis=1
            ).tolist(),
        }

    if task == "multiclass_classification":
        encoded = np.argmax(raw, axis=1)

        return {
            "task_type": task,
            "predictions": decode_predictions(
                encoded, artifacts, metadata
            ),
            "probabilities": raw.tolist(),
            "confidence": np.max(raw, axis=1).tolist(),
        }

    raise ValueError(f"Unsupported task type: {task}")


def prepare_image(image, image_size):
    from PIL import Image

    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            image = np.asarray(img.convert("RGB"))

    elif isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))

    image = np.asarray(image)

    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    if image.ndim != 3:
        raise ValueError("Image must be a 2D or 3D array.")

    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]
    elif image.shape[-1] != 3:
        raise ValueError("Image must have 1, 3 or 4 channels.")

    image = image.astype(np.float32)

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid pixel values.")

    if image.size and np.max(image) > 1:
        if np.min(image) < 0 or np.max(image) > 255:
            raise ValueError("Invalid image pixel range.")
        image /= 255.0

    if np.min(image) < 0:
        raise ValueError("Image values cannot be negative.")

    image = tf.image.resize_with_pad(
        image,
        image_size[0],
        image_size[1],
    )

    return tf.clip_by_value(image, 0.0, 1.0)


def predict_images(images, model, metadata, artifacts):
    image_size = metadata.get("image_size", [224, 224])

    if isinstance(images, (str, Path)):
        images = [images]

    if not isinstance(images, (list, tuple)):
        images = [images]

    if not images:
        raise ValueError("No images provided.")

    processed = [
        prepare_image(image, image_size)
        for image in images
    ]

    batch = tf.stack(processed)

    raw = np.asarray(
        model.predict(batch, verbose=0)
    )

    task = metadata.get("task_type", "binary_classification")

    if task == "regression":
        return {
            "task_type": task,
            "predictions": raw.tolist(),
        }

    if task == "binary_classification":
        positive = raw.reshape(-1) if raw.ndim == 1 else (
            raw[:, 0] if raw.shape[1] == 1 else raw[:, 1]
        )

        threshold = float(metadata.get("threshold", 0.5))
        encoded = (positive >= threshold).astype(int)

        probabilities = np.column_stack(
            [1 - positive, positive]
        )

        return {
            "task_type": task,
            "predictions": decode_predictions(
                encoded, artifacts, metadata
            ),
            "probabilities": probabilities.tolist(),
            "confidence": np.max(
                probabilities, axis=1
            ).tolist(),
        }

    if task == "multiclass_classification":
        encoded = np.argmax(raw, axis=1)

        return {
            "task_type": task,
            "predictions": decode_predictions(
                encoded, artifacts, metadata
            ),
            "probabilities": raw.tolist(),
            "confidence": np.max(raw, axis=1).tolist(),
        }

    raise ValueError(f"Unsupported task type: {task}")


def main():
    parser = argparse.ArgumentParser(
        description="Universal AI Studio model prediction"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="CSV/Excel file or image file."
    )

    parser.add_argument(
        "--output",
        default="predictions.json",
        help="Output JSON file."
    )

    args = parser.parse_args()

    metadata = load_metadata()
    model = load_model()
    artifacts = load_preprocessors()

    model_type = metadata.get("model_type", "tabular")

    if model_type == "image":
        result = predict_images(
            args.input, model, metadata, artifacts
        )
    else:
        result = predict_tabular(
            args.input, model, metadata, artifacts
        )

    output_path = Path(args.output)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print(f"Prediction saved: {output_path.resolve()}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path("dl_model_export")
        )

    # ---------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def _validate_model(model: Any) -> None:
        if model is None:
            raise ModelExportError("A trained model is required.")

        if not callable(getattr(model, "save", None)):
            raise ModelExportError(
                "Model must provide a TensorFlow/Keras save() method."
            )

        if not callable(getattr(model, "predict", None)):
            raise ModelExportError(
                "Model must provide a predict() method."
            )

    @staticmethod
    def _normalize_task(task_type: str) -> str:
        if not isinstance(task_type, str):
            raise ModelExportError("task_type must be a string.")

        value = task_type.strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "classification": "binary_classification",
            "binary": "binary_classification",
            "binary_classification": "binary_classification",
            "multiclass": "multiclass_classification",
            "multiclass_classification": "multiclass_classification",
            "regression": "regression",
        }

        if value not in aliases:
            raise ModelExportError(
                f"Unsupported task type: {task_type}"
            )

        return aliases[value]

    @staticmethod
    def _normalize_model_type(model_type: str) -> str:
        if not isinstance(model_type, str):
            raise ModelExportError("model_type must be a string.")

        value = model_type.strip().lower().replace("-", "_")

        aliases = {
            "ann": "tabular",
            "tabular": "tabular",
            "cnn": "image",
            "image": "image",
            "transfer_learning": "image",
            "transfer": "image",
        }

        if value not in aliases:
            raise ModelExportError(
                f"Unsupported model type: {model_type}"
            )

        return aliases[value]

    # ---------------------------------------------------------
    # JSON SERIALIZATION
    # ---------------------------------------------------------

    @classmethod
    def _make_json_safe(cls, value: Any) -> Any:
        """Convert common Python, NumPy and TensorFlow values to JSON."""

        if value is None or isinstance(value, (str, bool, int)):
            return value

        if isinstance(value, float):
            if not np.isfinite(value):
                return None
            return value

        if isinstance(value, np.generic):
            return cls._make_json_safe(value.item())

        if isinstance(value, np.ndarray):
            return cls._make_json_safe(value.tolist())

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, dict):
            return {
                str(key): cls._make_json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            return [
                cls._make_json_safe(item)
                for item in value
            ]

        if hasattr(value, "get_config") and callable(value.get_config):
            try:
                return cls._make_json_safe(value.get_config())
            except Exception:
                pass

        if hasattr(value, "numpy") and callable(value.numpy):
            try:
                return cls._make_json_safe(value.numpy())
            except Exception:
                pass

        if hasattr(value, "tolist") and callable(value.tolist):
            try:
                return cls._make_json_safe(value.tolist())
            except Exception:
                pass

        return str(value)

    @classmethod
    def _write_json(
        cls,
        path: Path,
        data: Any,
    ) -> None:
        try:
            safe_data = cls._make_json_safe(data)

            with path.open("w", encoding="utf-8") as file:
                json.dump(
                    safe_data,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )

        except Exception as exc:
            raise ModelExportError(
                f"Could not write JSON file {path.name}: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # MODEL INFORMATION
    # ---------------------------------------------------------

    @staticmethod
    def _get_model_input_shape(model: Any) -> Any:
        try:
            return str(model.input_shape)
        except Exception:
            return None

    @staticmethod
    def _get_model_output_shape(model: Any) -> Any:
        try:
            return str(model.output_shape)
        except Exception:
            return None

    @staticmethod
    def _get_model_summary(model: Any) -> dict[str, Any]:
        try:
            return {
                "total_parameters": int(model.count_params()),
                "trainable_parameters": int(
                    sum(
                        np.prod(weight.shape)
                        for weight in model.trainable_weights
                    )
                ),
                "non_trainable_parameters": int(
                    sum(
                        np.prod(weight.shape)
                        for weight in model.non_trainable_weights
                    )
                ),
            }
        except Exception:
            return {}

    # ---------------------------------------------------------
    # MODEL EXPORT
    # ---------------------------------------------------------

    def _export_keras_model(
        self,
        model: Any,
        destination: Path,
    ) -> Path:
        self._validate_model(model)

        model_path = destination / "model.keras"

        try:
            model.save(
                str(model_path),
                overwrite=True,
                include_optimizer=True,
            )
        except TypeError:
            try:
                model.save(
                    str(model_path),
                    overwrite=True,
                )
            except Exception as exc:
                raise ModelExportError(
                    f"Could not export Keras model: {exc}"
                ) from exc
        except Exception as exc:
            raise ModelExportError(
                f"Could not export Keras model: {exc}"
            ) from exc

        if not model_path.exists():
            raise ModelExportError(
                "Keras model save operation did not create model.keras."
            )

        return model_path

    # ---------------------------------------------------------
    # PREPROCESSOR EXPORT
    # ---------------------------------------------------------

    @staticmethod
    def _export_preprocessors(
        destination: Path,
        preprocessor: Any = None,
        target_encoder: Any = None,
    ) -> Optional[Path]:

        if preprocessor is None and target_encoder is None:
            return None

        try:
            import joblib
        except ImportError as exc:
            raise ModelExportError(
                "joblib is required to export preprocessing objects."
            ) from exc

        artifacts = {
            "preprocessor": preprocessor,
            "target_encoder": target_encoder,
        }

        path = destination / "preprocessors.joblib"

        try:
            joblib.dump(
                artifacts,
                path,
                compress=3,
            )
        except Exception as exc:
            raise ModelExportError(
                f"Could not export preprocessing artifacts: {exc}"
            ) from exc

        return path

    # ---------------------------------------------------------
    # REQUIREMENTS EXPORT
    # ---------------------------------------------------------

    def _export_requirements(
        self,
        destination: Path,
        additional_requirements: Optional[list[str]] = None,
    ) -> Path:

        requirements = list(self.DEFAULT_REQUIREMENTS)

        if additional_requirements:
            for requirement in additional_requirements:
                if not isinstance(requirement, str):
                    raise ModelExportError(
                        "Each additional requirement must be a string."
                    )

                requirement = requirement.strip()

                if not requirement:
                    continue

                if "\n" in requirement or "\r" in requirement:
                    raise ModelExportError(
                        "Requirements cannot contain newlines."
                    )

                if requirement not in requirements:
                    requirements.append(requirement)

        path = destination / "requirements.txt"

        try:
            path.write_text(
                "\n".join(requirements) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            raise ModelExportError(
                f"Could not write requirements.txt: {exc}"
            ) from exc

        return path

    # ---------------------------------------------------------
    # PREDICTION SCRIPT EXPORT
    # ---------------------------------------------------------

    def _export_prediction_script(
        self,
        destination: Path,
    ) -> Path:

        path = destination / "predict.py"

        try:
            path.write_text(
                self.PREDICTION_SCRIPT.strip() + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            raise ModelExportError(
                f"Could not write prediction script: {exc}"
            ) from exc

        return path

    # ---------------------------------------------------------
    # ZIP EXPORT
    # ---------------------------------------------------------

    @staticmethod
    def _create_zip(
        source_dir: Path,
        zip_path: Path,
    ) -> Path:

        try:
            zip_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with zipfile.ZipFile(
                zip_path,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:

                for file_path in sorted(source_dir.rglob("*")):
                    if not file_path.is_file():
                        continue

                    relative_path = file_path.relative_to(source_dir)

                    archive.write(
                        file_path,
                        arcname=relative_path.as_posix(),
                    )

            if not zip_path.exists():
                raise ModelExportError(
                    "ZIP file was not created."
                )

            with zipfile.ZipFile(zip_path, "r") as archive:
                if archive.testzip() is not None:
                    raise ModelExportError(
                        "ZIP archive integrity check failed."
                    )

            return zip_path

        except ModelExportError:
            raise
        except Exception as exc:
            raise ModelExportError(
                f"Could not create ZIP package: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # MAIN EXPORT METHOD
    # ---------------------------------------------------------

    def export(
        self,
        model: Any,
        task_type: str,
        model_type: str = "tabular",
        preprocessor: Any = None,
        target_encoder: Any = None,
        feature_columns: Optional[list[str]] = None,
        class_names: Optional[list[str]] = None,
        image_size: Any = 224,
        threshold: float = 0.5,
        training_config: Optional[dict[str, Any]] = None,
        evaluation_report: Optional[dict[str, Any]] = None,
        model_name: str = "Deep Learning Model",
        additional_metadata: Optional[dict[str, Any]] = None,
        additional_requirements: Optional[list[str]] = None,
        create_zip: bool = True,
        zip_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Export a complete trained model deployment package.

        Returns:
            Dictionary containing export paths and package information.
        """

        self._validate_model(model)

        task_type = self._normalize_task(task_type)
        model_type = self._normalize_model_type(model_type)

        if not isinstance(model_name, str) or not model_name.strip():
            raise ModelExportError(
                "model_name must be a non-empty string."
            )

        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float, np.integer, np.floating)
        ):
            raise ModelExportError(
                "threshold must be numeric."
            )

        if not 0 <= float(threshold) <= 1:
            raise ModelExportError(
                "threshold must be between 0 and 1."
            )

        if image_size is None:
            normalized_image_size = [224, 224]
        elif isinstance(image_size, (int, np.integer)) and not isinstance(
            image_size, (bool, np.bool_)
        ):
            normalized_image_size = [int(image_size), int(image_size)]
        elif isinstance(image_size, (list, tuple)) and len(image_size) == 2:
            normalized_image_size = list(image_size)
        else:
            raise ModelExportError(
                "image_size must be an integer or a pair of dimensions."
            )

        for dimension in normalized_image_size:
            if (
                isinstance(dimension, (bool, np.bool_))
                or not isinstance(dimension, (int, np.integer))
                or int(dimension) <= 0
            ):
                raise ModelExportError(
                    "Image dimensions must be positive integers."
                )

        normalized_image_size = [
            int(value) for value in normalized_image_size
        ]

        if feature_columns is not None:
            if not isinstance(feature_columns, (list, tuple)):
                raise ModelExportError(
                    "feature_columns must be a list or tuple."
                )

            if not all(isinstance(col, str) for col in feature_columns):
                raise ModelExportError(
                    "Feature column names must be strings."
                )

        if class_names is not None:
            if not isinstance(class_names, (list, tuple)):
                raise ModelExportError(
                    "class_names must be a list or tuple."
                )

        destination = self.output_dir.expanduser().resolve()

        try:
            destination.mkdir(
                parents=True,
                exist_ok=True,
            )
        except Exception as exc:
            raise ModelExportError(
                f"Could not create export directory: {exc}"
            ) from exc

        try:
            model_path = self._export_keras_model(
                model,
                destination,
            )

            preprocessor_path = self._export_preprocessors(
                destination,
                preprocessor=preprocessor,
                target_encoder=target_encoder,
            )

            metadata = {
                "format_version": self.FORMAT_VERSION,
                "model_name": model_name.strip(),
                "model_type": model_type,
                "task_type": task_type,
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "model_file": "model.keras",
                "preprocessors_file": (
                    "preprocessors.joblib"
                    if preprocessor_path is not None
                    else None
                ),
                "feature_columns": (
                    list(feature_columns)
                    if feature_columns is not None
                    else None
                ),
                "class_names": (
                    list(class_names)
                    if class_names is not None
                    else None
                ),
                "image_size": normalized_image_size,
                "threshold": float(threshold),
                "input_shape": self._get_model_input_shape(model),
                "output_shape": self._get_model_output_shape(model),
                "model_summary": self._get_model_summary(model),
            }

            if additional_metadata:
                if not isinstance(additional_metadata, dict):
                    raise ModelExportError(
                        "additional_metadata must be a dictionary."
                    )

                metadata["additional_metadata"] = additional_metadata

            metadata_path = destination / "metadata.json"

            self._write_json(
                metadata_path,
                metadata,
            )

            config_path = destination / "training_config.json"

            self._write_json(
                config_path,
                training_config or {},
            )

            evaluation_path = destination / "evaluation_report.json"

            self._write_json(
                evaluation_path,
                evaluation_report or {},
            )

            script_path = self._export_prediction_script(
                destination
            )

            requirements_path = self._export_requirements(
                destination,
                additional_requirements,
            )

            zip_file = None

            if create_zip:
                if zip_path is None:
                    zip_file = destination.parent / (
                        destination.name + ".zip"
                    )
                else:
                    zip_file = Path(zip_path).expanduser().resolve()

                # Prevent putting the ZIP inside its own source directory.
                if zip_file == destination or destination in zip_file.parents:
                    raise ModelExportError(
                        "ZIP file must be outside the export directory."
                    )

                zip_file = self._create_zip(
                    destination,
                    zip_file,
                )

            return {
                "success": True,
                "model_name": model_name.strip(),
                "export_directory": str(destination),
                "model_path": str(model_path),
                "preprocessor_path": (
                    str(preprocessor_path)
                    if preprocessor_path is not None
                    else None
                ),
                "metadata_path": str(metadata_path),
                "training_config_path": str(config_path),
                "evaluation_report_path": str(evaluation_path),
                "prediction_script_path": str(script_path),
                "requirements_path": str(requirements_path),
                "zip_path": (
                    str(zip_file)
                    if zip_file is not None
                    else None
                ),
                "files": sorted(
                    file.name
                    for file in destination.iterdir()
                    if file.is_file()
                ),
                "metadata": self._make_json_safe(metadata),
            }

        except ModelExportError:
            raise
        except Exception as exc:
            raise ModelExportError(
                f"Model export failed: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # CONVENIENCE METHODS
    # ---------------------------------------------------------

    def export_model(
        self,
        model: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Backward-friendly alias for export()."""
        return self.export(model=model, **kwargs)

    @staticmethod
    def verify_export(export_dir: str) -> dict[str, Any]:
        """Verify the basic files in an exported package."""

        directory = Path(export_dir).expanduser().resolve()

        if not directory.exists() or not directory.is_dir():
            raise ModelExportError(
                "Export directory does not exist."
            )

        required = [
            "model.keras",
            "metadata.json",
            "training_config.json",
            "evaluation_report.json",
            "predict.py",
            "requirements.txt",
        ]

        missing = [
            name for name in required
            if not (directory / name).is_file()
        ]

        if missing:
            return {
                "valid": False,
                "missing_files": missing,
            }

        try:
            with (directory / "metadata.json").open(
                "r", encoding="utf-8"
            ) as file:
                metadata = json.load(file)

            with (directory / "training_config.json").open(
                "r", encoding="utf-8"
            ) as file:
                json.load(file)

            with (directory / "evaluation_report.json").open(
                "r", encoding="utf-8"
            ) as file:
                json.load(file)

        except Exception as exc:
            return {
                "valid": False,
                "error": str(exc),
            }

        if metadata.get("preprocessors_file"):
            if not (
                directory / metadata["preprocessors_file"]
            ).is_file():
                return {
                    "valid": False,
                    "error": "Preprocessor artifact is missing.",
                }

        return {
            "valid": True,
            "missing_files": [],
            "model_name": metadata.get("model_name"),
            "model_type": metadata.get("model_type"),
            "task_type": metadata.get("task_type"),
        }


# -------------------------------------------------------------
# HELPER FUNCTION
# -------------------------------------------------------------

def export_model(
    model: Any,
    output_dir: str,
    task_type: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience function to export a trained Keras model."""

    exporter = ModelExporter(output_dir=output_dir)

    return exporter.export(
        model=model,
        task_type=task_type,
        **kwargs,
    )


__all__ = [
    "ModelExportError",
    "ModelExporter",
    "export_model",
]
