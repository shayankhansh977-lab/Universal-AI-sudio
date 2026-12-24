
"""
Universal AI Studio - Deep Learning Predictor

Supports:
- Tabular ANN predictions
- CNN image predictions
- Transfer Learning image predictions
- Single and batch predictions
- CSV and Excel input
- Image paths, PIL images and NumPy arrays
- Classification probabilities and confidence scores
- Class-name decoding
- JSON-compatible and DataFrame outputs
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image, UnidentifiedImageError


class PredictionError(Exception):
    """Raised when prediction fails."""


class DeepLearningPredictor:
    """Production-oriented prediction interface for Keras models."""

    SUPPORTED_TASKS = {
        "binary_classification",
        "multiclass_classification",
        "regression",
    }

    def __init__(
        self,
        model: Any,
        task_type: str = "classification",
        model_type: str = "tabular",
        preprocessor: Any = None,
        target_encoder: Any = None,
        feature_columns: Optional[list[str]] = None,
        class_names: Optional[list[str]] = None,
        image_size: Union[int, tuple[int, int]] = 224,
        batch_size: int = 32,
        threshold: float = 0.5,
    ):
        if model is None or not callable(getattr(model, "predict", None)):
            raise PredictionError(
                "A valid trained model with a predict() method is required."
            )

        self.model = model
        self.task_type = self._normalize_task(task_type)
        self.model_type = self._normalize_model_type(model_type)

        self.preprocessor = preprocessor
        self.target_encoder = target_encoder

        self.feature_columns = (
            list(feature_columns)
            if feature_columns is not None
            else None
        )

        self.class_names = (
            [str(name) for name in class_names]
            if class_names is not None
            else None
        )

        self.image_size = self._validate_image_size(image_size)
        self.batch_size = self._validate_positive_integer(
            batch_size, "batch_size"
        )

        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float, np.integer, np.floating)
        ):
            raise PredictionError(
                "threshold must be a numeric value."
            )

        if not 0 <= float(threshold) <= 1:
            raise PredictionError(
                "threshold must be between 0 and 1."
            )

        self.threshold = float(threshold)

    # ---------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def _validate_image_size(
        image_size: Union[int, tuple[int, int], list[int]],
    ) -> tuple[int, int]:
        """Validate and normalize image size to (height, width)."""

        if isinstance(image_size, (bool, np.bool_)):
            raise PredictionError(
                "image_size must be a positive integer or a tuple/list "
                "of two positive integers."
            )

        if isinstance(image_size, (int, np.integer)):
            size = int(image_size)

            if size <= 0:
                raise PredictionError(
                    "image_size must be greater than zero."
                )

            return (size, size)

        if isinstance(image_size, (tuple, list)):
            if len(image_size) != 2:
                raise PredictionError(
                    "image_size must contain exactly two values: "
                    "(height, width)."
                )

            height, width = image_size
            dimensions = []

            for value in (height, width):
                if isinstance(value, (bool, np.bool_)) or not isinstance(
                    value, (int, np.integer)
                ):
                    raise PredictionError(
                        "Image height and width must be positive integers."
                    )

                value = int(value)

                if value <= 0:
                    raise PredictionError(
                        "Image height and width must be greater than zero."
                    )

                dimensions.append(value)

            return (dimensions[0], dimensions[1])

        raise PredictionError(
            "image_size must be an integer or a tuple/list of two "
            "positive integers."
        )

    @staticmethod
    def _validate_positive_integer(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(
            value, (int, np.integer)
        ):
            raise PredictionError(
                f"{name} must be a positive integer."
            )

        if value <= 0:
            raise PredictionError(
                f"{name} must be greater than zero."
            )

        return int(value)

    @staticmethod
    def _normalize_task(task_type: str) -> str:
        if not isinstance(task_type, str):
            raise PredictionError("task_type must be a string.")

        task = (
            task_type.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        aliases = {
            "classification": "binary_classification",
            "binary": "binary_classification",
            "binary_classification": "binary_classification",
            "multiclass": "multiclass_classification",
            "multi_class": "multiclass_classification",
            "multiclass_classification": "multiclass_classification",
            "regression": "regression",
        }

        if task not in aliases:
            raise PredictionError(
                f"Unsupported task type: {task_type}"
            )

        return aliases[task]

    @staticmethod
    def _normalize_model_type(model_type: str) -> str:
        if not isinstance(model_type, str):
            raise PredictionError("model_type must be a string.")

        value = model_type.strip().lower().replace("-", "_")

        aliases = {
            "tabular": "tabular",
            "ann": "tabular",
            "image": "image",
            "cnn": "image",
            "transfer_learning": "image",
            "transfer": "image",
        }

        if value not in aliases:
            raise PredictionError(
                "model_type must be tabular/ann or image/cnn/transfer_learning."
            )

        return aliases[value]

    @staticmethod
    def _validate_numeric_predictions(
        predictions: Any,
    ) -> np.ndarray:

        try:
            predictions = np.asarray(predictions)
        except Exception as exc:
            raise PredictionError(
                f"Could not convert model predictions: {exc}"
            ) from exc

        if predictions.size == 0:
            raise PredictionError(
                "The model returned empty predictions."
            )

        if not np.issubdtype(predictions.dtype, np.number):
            raise PredictionError(
                "Model predictions must be numeric."
            )

        if not np.all(np.isfinite(predictions)):
            raise PredictionError(
                "Model predictions contain NaN or infinite values."
            )

        if predictions.ndim == 0:
            raise PredictionError(
                "Model predictions must contain a sample dimension."
            )

        return predictions

    def _run_model(
        self,
        inputs: Any,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:

        effective_batch_size = (
            self._validate_positive_integer(
                batch_size, "batch_size"
            )
            if batch_size is not None
            else self.batch_size
        )

        try:
            predictions = self.model.predict(
                inputs,
                batch_size=effective_batch_size,
                verbose=0,
            )
        except TypeError:
            # Supports custom models whose predict() does not
            # accept Keras-specific keyword arguments.
            try:
                predictions = self.model.predict(inputs)
            except Exception as exc:
                raise PredictionError(
                    f"Model prediction failed: {exc}"
                ) from exc
        except Exception as exc:
            raise PredictionError(
                f"Model prediction failed: {exc}"
            ) from exc

        if isinstance(predictions, (list, tuple)):
            if len(predictions) != 1:
                raise PredictionError(
                    "Multi-output models are not supported."
                )
            predictions = predictions[0]

        if isinstance(predictions, dict):
            raise PredictionError(
                "Dictionary/multi-output predictions are not supported."
            )

        return self._validate_numeric_predictions(predictions)

    # ---------------------------------------------------------
    # CLASS DECODING
    # ---------------------------------------------------------

    def _decode_classes(
        self,
        encoded_predictions: np.ndarray,
    ) -> list[Any]:

        decoded = encoded_predictions.astype(int)

        if self.target_encoder is not None:
            if not callable(
                getattr(self.target_encoder, "inverse_transform", None)
            ):
                raise PredictionError(
                    "target_encoder must provide inverse_transform()."
                )

            try:
                return self.target_encoder.inverse_transform(
                    decoded
                ).tolist()
            except Exception as exc:
                raise PredictionError(
                    f"Could not decode predicted classes: {exc}"
                ) from exc

        if self.class_names is not None:
            if np.any(decoded < 0) or np.any(
                decoded >= len(self.class_names)
            ):
                raise PredictionError(
                    "Predicted class index does not match class_names."
                )

            return [
                self.class_names[index]
                for index in decoded
            ]

        return decoded.tolist()

    def _classification_result(
        self,
        raw_predictions: np.ndarray,
    ) -> dict[str, Any]:

        if raw_predictions.ndim == 1:
            raw_predictions = raw_predictions.reshape(-1, 1)

        if raw_predictions.ndim != 2:
            raise PredictionError(
                "Classification output must be a 1D or 2D array."
            )

        if self.task_type == "binary_classification":

            if raw_predictions.shape[1] == 1:
                positive_probability = raw_predictions[:, 0]

            elif raw_predictions.shape[1] == 2:
                positive_probability = raw_predictions[:, 1]

            else:
                raise PredictionError(
                    "Binary classification requires one or two output units."
                )

            if (
                np.any(positive_probability < 0)
                or np.any(positive_probability > 1)
            ):
                raise PredictionError(
                    "Binary model outputs must be probabilities between 0 and 1."
                )

            encoded = (
                positive_probability >= self.threshold
            ).astype(int)

            probabilities = np.column_stack(
                [
                    1.0 - positive_probability,
                    positive_probability,
                ]
            )

            decoded = self._decode_classes(encoded)

            confidence = np.max(probabilities, axis=1)

            return {
                "task_type": self.task_type,
                "predictions": decoded,
                "encoded_predictions": encoded.tolist(),
                "probabilities": probabilities.tolist(),
                "confidence": confidence.tolist(),
                "threshold": self.threshold,
            }

        if raw_predictions.shape[1] < 2:
            raise PredictionError(
                "Multiclass classification requires at least two output units."
            )

        if (
            np.any(raw_predictions < 0)
            or np.any(raw_predictions > 1)
        ):
            raise PredictionError(
                "Multiclass model outputs must be probabilities between 0 and 1."
            )

        row_sums = np.sum(raw_predictions, axis=1)

        if not np.allclose(row_sums, 1.0, atol=1e-3):
            raise PredictionError(
                "Multiclass output rows must sum to approximately 1. "
                "Check that the model uses softmax."
            )

        encoded = np.argmax(raw_predictions, axis=1)
        decoded = self._decode_classes(encoded)
        confidence = np.max(raw_predictions, axis=1)

        return {
            "task_type": self.task_type,
            "predictions": decoded,
            "encoded_predictions": encoded.tolist(),
            "probabilities": raw_predictions.tolist(),
            "confidence": confidence.tolist(),
        }

    def _format_predictions(
        self,
        raw_predictions: np.ndarray,
    ) -> dict[str, Any]:

        raw_predictions = self._validate_numeric_predictions(
            raw_predictions
        )

        if self.task_type == "regression":

            if raw_predictions.ndim == 1:
                values = raw_predictions.tolist()

            elif raw_predictions.ndim == 2:
                if raw_predictions.shape[1] == 1:
                    values = raw_predictions[:, 0].tolist()
                else:
                    values = raw_predictions.tolist()

            else:
                raise PredictionError(
                    "Regression output must be 1D or 2D."
                )

            return {
                "task_type": "regression",
                "predictions": values,
            }

        return self._classification_result(raw_predictions)

    # ---------------------------------------------------------
    # TABULAR PREDICTION
    # ---------------------------------------------------------

    def _prepare_tabular_input(
        self,
        data: Any,
        apply_preprocessing: bool = True,
    ) -> np.ndarray:

        if isinstance(data, (str, os.PathLike)):
            path = Path(data)

            if not path.exists() or not path.is_file():
                raise PredictionError(
                    f"Input file does not exist: {path}"
                )

            suffix = path.suffix.lower()

            try:
                if suffix == ".csv":
                    data = pd.read_csv(path)
                elif suffix in (".xlsx", ".xls"):
                    data = pd.read_excel(path)
                else:
                    raise PredictionError(
                        "Tabular input file must be CSV, XLSX or XLS."
                    )
            except PredictionError:
                raise
            except Exception as exc:
                raise PredictionError(
                    f"Could not read tabular file: {exc}"
                ) from exc

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        elif isinstance(data, list) and data and isinstance(
            data[0], dict
        ):
            data = pd.DataFrame(data)

        if isinstance(data, pd.DataFrame):

            if data.empty:
                raise PredictionError(
                    "Tabular input cannot be empty."
                )

            if self.feature_columns is not None:
                missing = [
                    col for col in self.feature_columns
                    if col not in data.columns
                ]

                if missing:
                    raise PredictionError(
                        f"Missing required feature columns: {missing}"
                    )

                data = data[self.feature_columns]

            if apply_preprocessing and self.preprocessor is not None:
                if not callable(
                    getattr(self.preprocessor, "transform", None)
                ):
                    raise PredictionError(
                        "preprocessor must provide transform()."
                    )

                try:
                    data = self.preprocessor.transform(data)
                except Exception as exc:
                    raise PredictionError(
                        f"Tabular preprocessing failed: {exc}"
                    ) from exc

            elif apply_preprocessing and self.preprocessor is None:
                # DataFrame can be used directly only when it
                # contains numeric model-ready features.
                try:
                    data = data.to_numpy(dtype=np.float32)
                except Exception as exc:
                    raise PredictionError(
                        "Input contains non-numeric features but no fitted "
                        "preprocessor was supplied."
                    ) from exc

        else:
            try:
                data = np.asarray(data)
            except Exception as exc:
                raise PredictionError(
                    f"Could not convert tabular input: {exc}"
                ) from exc

        if hasattr(data, "toarray"):
            data = data.toarray()

        try:
            array = np.asarray(data, dtype=np.float32)
        except Exception as exc:
            raise PredictionError(
                f"Tabular features must be numeric after preprocessing: {exc}"
            ) from exc

        if array.ndim == 1:
            array = array.reshape(1, -1)

        if array.ndim != 2:
            raise PredictionError(
                "Tabular input must be a 2D feature array."
            )

        if array.shape[0] == 0 or array.shape[1] == 0:
            raise PredictionError(
                "Tabular input must contain samples and features."
            )

        if not np.all(np.isfinite(array)):
            raise PredictionError(
                "Tabular input contains NaN or infinite values."
            )

        return array

    def predict_tabular(
        self,
        data: Any,
        batch_size: Optional[int] = None,
        apply_preprocessing: bool = True,
    ) -> dict[str, Any]:
        """Predict one or more tabular samples."""

        if self.model_type != "tabular":
            raise PredictionError(
                "This predictor is configured for image models."
            )

        try:
            features = self._prepare_tabular_input(
                data,
                apply_preprocessing=apply_preprocessing,
            )

            raw_predictions = self._run_model(
                features,
                batch_size=batch_size,
            )

            if len(raw_predictions) != len(features):
                raise PredictionError(
                    "Number of predictions does not match input samples."
                )

            result = self._format_predictions(raw_predictions)

            result["number_of_samples"] = int(len(features))
            result["model_type"] = "tabular"

            return result

        except PredictionError:
            raise
        except Exception as exc:
            raise PredictionError(
                f"Tabular prediction failed: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # IMAGE PREPROCESSING
    # ---------------------------------------------------------

    @staticmethod
    def _load_image_file(path: Union[str, os.PathLike]) -> np.ndarray:

        image_path = Path(path)

        if not image_path.exists() or not image_path.is_file():
            raise PredictionError(
                f"Image file does not exist: {image_path}"
            )

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                return np.asarray(image, dtype=np.uint8)

        except (UnidentifiedImageError, OSError) as exc:
            raise PredictionError(
                f"Could not read image {image_path}: {exc}"
            ) from exc

    @staticmethod
    def _validate_image_array(image: Any) -> np.ndarray:

        try:
            image = np.asarray(image)
        except Exception as exc:
            raise PredictionError(
                f"Could not convert image into an array: {exc}"
            ) from exc

        if image.ndim == 2:
            image = np.stack(
                [image, image, image],
                axis=-1,
            )

        if image.ndim != 3:
            raise PredictionError(
                "Each image must have height, width and channels."
            )

        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)

        elif image.shape[-1] == 4:
            image = image[..., :3]

        elif image.shape[-1] != 3:
            raise PredictionError(
                "Images must have 1, 3 or 4 channels."
            )

        if not np.issubdtype(image.dtype, np.number):
            raise PredictionError(
                "Image pixels must be numeric."
            )

        if not np.all(np.isfinite(image)):
            raise PredictionError(
                "Image contains NaN or infinite pixel values."
            )

        image = image.astype(np.float32)

        if image.size and np.max(image) > 1.0:
            if np.min(image) < 0 or np.max(image) > 255:
                raise PredictionError(
                    "Image pixel values must be between 0 and 255."
                )

            image = image / 255.0

        elif np.min(image) < 0:
            raise PredictionError(
                "Normalized image values cannot be negative."
            )

        return image

    def _prepare_single_image(self, image: Any) -> tf.Tensor:

        if isinstance(image, (str, os.PathLike)):
            image = self._load_image_file(image)

        elif isinstance(image, Image.Image):
            image = np.asarray(
                image.convert("RGB"),
                dtype=np.uint8,
            )

        image = self._validate_image_array(image)

        height, width = self.image_size

        try:
            tensor = tf.convert_to_tensor(
                image,
                dtype=tf.float32,
            )

            tensor = tf.image.resize_with_pad(
                tensor,
                target_height=height,
                target_width=width,
                method="bilinear",
            )

            tensor = tf.clip_by_value(
                tensor,
                0.0,
                1.0,
            )

            return tensor

        except Exception as exc:
            raise PredictionError(
                f"Image preprocessing failed: {exc}"
            ) from exc

    def _prepare_image_batch(self, images: Any) -> tf.Tensor:

        if isinstance(images, (str, os.PathLike, Image.Image)):
            images = [images]

        elif isinstance(images, np.ndarray):

            if images.ndim in (2, 3):
                images = [images]

            elif images.ndim == 4:
                images = list(images)

            else:
                raise PredictionError(
                    "Image array must be 2D, 3D or 4D."
                )

        elif isinstance(images, (list, tuple)):
            if len(images) == 0:
                raise PredictionError(
                    "Image batch cannot be empty."
                )

        else:
            raise PredictionError(
                "Unsupported image input type."
            )

        if not isinstance(images, (list, tuple)):
            images = [images]

        processed = []

        for index, image in enumerate(images):
            try:
                processed.append(
                    self._prepare_single_image(image)
                )
            except PredictionError as exc:
                raise PredictionError(
                    f"Image at batch index {index}: {exc}"
                ) from exc

        try:
            return tf.stack(processed, axis=0)
        except Exception as exc:
            raise PredictionError(
                f"Could not create image batch: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # IMAGE PREDICTION
    # ---------------------------------------------------------

    def predict_images(
        self,
        images: Any,
        batch_size: Optional[int] = None,
    ) -> dict[str, Any]:
        """Predict one or more images."""

        if self.model_type != "image":
            raise PredictionError(
                "This predictor is configured for tabular models."
            )

        try:
            image_batch = self._prepare_image_batch(images)

            raw_predictions = self._run_model(
                image_batch,
                batch_size=batch_size,
            )

            if len(raw_predictions) != int(image_batch.shape[0]):
                raise PredictionError(
                    "Number of predictions does not match image count."
                )

            result = self._format_predictions(raw_predictions)

            result["number_of_samples"] = int(image_batch.shape[0])
            result["model_type"] = "image"

            return result

        except PredictionError:
            raise
        except Exception as exc:
            raise PredictionError(
                f"Image prediction failed: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # GENERAL PREDICTION INTERFACE
    # ---------------------------------------------------------

    def predict(
        self,
        data: Any,
        batch_size: Optional[int] = None,
        apply_preprocessing: bool = True,
    ) -> dict[str, Any]:
        """Automatically route input to the correct prediction method."""

        if self.model_type == "tabular":
            return self.predict_tabular(
                data,
                batch_size=batch_size,
                apply_preprocessing=apply_preprocessing,
            )

        return self.predict_images(
            data,
            batch_size=batch_size,
        )

    # ---------------------------------------------------------
    # FILE PREDICTION
    # ---------------------------------------------------------

    def predict_from_file(
        self,
        file_path: Union[str, os.PathLike],
        batch_size: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Predict from a CSV/Excel file or an image file.

        For tabular models: CSV, XLSX, XLS.
        For image models: common image formats supported by Pillow.
        """

        path = Path(file_path)

        if not path.exists() or not path.is_file():
            raise PredictionError(
                f"File does not exist: {path}"
            )

        suffix = path.suffix.lower()

        if self.model_type == "tabular":
            if suffix not in (".csv", ".xlsx", ".xls"):
                raise PredictionError(
                    "Tabular prediction requires CSV, XLSX or XLS."
                )

            return self.predict_tabular(
                path,
                batch_size=batch_size,
            )

        if suffix not in (
            ".jpg", ".jpeg", ".png", ".bmp",
            ".gif", ".webp", ".tif", ".tiff",
        ):
            raise PredictionError(
                "Unsupported image file format."
            )

        return self.predict_images(
            path,
            batch_size=batch_size,
        )

    # ---------------------------------------------------------
    # DATAFRAME OUTPUT
    # ---------------------------------------------------------

    def predict_to_dataframe(
        self,
        data: Any,
        batch_size: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return prediction results as a pandas DataFrame."""

        result = self.predict(
            data,
            batch_size=batch_size,
        )

        output = {
            "prediction": result["predictions"]
        }

        if "confidence" in result:
            output["confidence"] = result["confidence"]

        if "encoded_predictions" in result:
            output["encoded_prediction"] = (
                result["encoded_predictions"]
            )

        if "probabilities" in result:
            probabilities = result["probabilities"]

            if probabilities and isinstance(
                probabilities[0], list
            ):
                for class_index in range(len(probabilities[0])):
                    output[f"probability_class_{class_index}"] = [
                        row[class_index]
                        for row in probabilities
                    ]

        return pd.DataFrame(output)

    # ---------------------------------------------------------
    # JSON OUTPUT
    # ---------------------------------------------------------

    @staticmethod
    def to_json(
        prediction_results: dict[str, Any],
        indent: int = 2,
    ) -> str:

        import json

        if not isinstance(prediction_results, dict):
            raise PredictionError(
                "prediction_results must be a dictionary."
            )

        try:
            return json.dumps(
                prediction_results,
                indent=indent,
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise PredictionError(
                f"Could not convert predictions to JSON: {exc}"
            ) from exc


# -------------------------------------------------------------
# BACKWARD-FRIENDLY ALIASES AND HELPER FUNCTIONS
# -------------------------------------------------------------

ModelPredictor = DeepLearningPredictor


def predict_tabular(
    model: Any,
    data: Any,
    task_type: str = "classification",
    **kwargs: Any,
) -> dict[str, Any]:

    predictor_options = {}

    allowed_options = {
        "preprocessor",
        "target_encoder",
        "feature_columns",
        "class_names",
        "batch_size",
        "threshold",
    }

    for key in list(kwargs.keys()):
        if key in allowed_options:
            predictor_options[key] = kwargs.pop(key)

    if kwargs:
        raise PredictionError(
            f"Unexpected arguments: {sorted(kwargs.keys())}"
        )

    predictor = DeepLearningPredictor(
        model=model,
        task_type=task_type,
        model_type="tabular",
        **predictor_options,
    )

    return predictor.predict_tabular(data)


def predict_images(
    model: Any,
    images: Any,
    task_type: str = "classification",
    **kwargs: Any,
) -> dict[str, Any]:

    predictor_options = {}

    allowed_options = {
        "class_names",
        "image_size",
        "batch_size",
        "threshold",
    }

    for key in list(kwargs.keys()):
        if key in allowed_options:
            predictor_options[key] = kwargs.pop(key)

    if kwargs:
        raise PredictionError(
            f"Unexpected arguments: {sorted(kwargs.keys())}"
        )

    predictor = DeepLearningPredictor(
        model=model,
        task_type=task_type,
        model_type="image",
        **predictor_options,
    )

    return predictor.predict_images(images)


__all__ = [
    "PredictionError",
    "DeepLearningPredictor",
    "ModelPredictor",
    "predict_tabular",
    "predict_images",
]
