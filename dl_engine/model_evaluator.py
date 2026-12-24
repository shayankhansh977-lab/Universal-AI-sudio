
"""
Universal AI Studio - Deep Learning Model Evaluator

Supports:
- Binary classification
- Multiclass classification
- Regression
- ANN, CNN and Transfer Learning Keras models
- Classification and regression metrics
- JSON-compatible evaluation reports
"""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


class ModelEvaluationError(Exception):
    """Raised when model evaluation fails."""


class ModelEvaluator:
    """Evaluate trained TensorFlow/Keras models."""

    SUPPORTED_TASKS = {
        "binary_classification",
        "multiclass_classification",
        "regression",
    }

    def __init__(
        self,
        batch_size: int = 32,
        threshold: float = 0.5,
        verbose: int = 0,
        zero_division: int = 0,
    ):
        self.batch_size = self._validate_positive_integer(
            batch_size, "batch_size"
        )

        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float, np.integer, np.floating)
        ):
            raise ModelEvaluationError(
                "threshold must be a numeric value."
            )

        if not math.isfinite(float(threshold)):
            raise ModelEvaluationError(
                "threshold must be finite."
            )

        if not 0.0 <= float(threshold) <= 1.0:
            raise ModelEvaluationError(
                "threshold must be between 0 and 1."
            )

        self.threshold = float(threshold)

        if isinstance(verbose, bool) or verbose not in (0, 1, 2):
            raise ModelEvaluationError(
                "verbose must be 0, 1, or 2."
            )

        if zero_division not in (0, 1, "warn"):
            raise ModelEvaluationError(
                "zero_division must be 0, 1, or 'warn'."
            )

        self.verbose = verbose
        self.zero_division = zero_division

    @staticmethod
    def _validate_positive_integer(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ModelEvaluationError(
                f"{name} must be a positive integer."
            )

        if value <= 0:
            raise ModelEvaluationError(
                f"{name} must be greater than zero."
            )

        return int(value)

    @staticmethod
    def _to_numpy(data: Any, name: str) -> np.ndarray:
        try:
            if isinstance(data, tf.Tensor):
                data = data.numpy()

            array = np.asarray(data)

        except Exception as exc:
            raise ModelEvaluationError(
                f"Could not convert {name} into a NumPy array: {exc}"
            ) from exc

        if array.size == 0:
            raise ModelEvaluationError(
                f"{name} cannot be empty."
            )

        return array

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """Convert NumPy values into JSON-compatible Python values."""

        if isinstance(value, dict):
            return {
                str(key): ModelEvaluator._json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                ModelEvaluator._json_safe(item)
                for item in value
            ]

        if isinstance(value, np.ndarray):
            return ModelEvaluator._json_safe(value.tolist())

        if isinstance(value, np.integer):
            return int(value)

        if isinstance(value, np.floating):
            value = float(value)
            return value if math.isfinite(value) else None

        if isinstance(value, np.bool_):
            return bool(value)

        if isinstance(value, float):
            return value if math.isfinite(value) else None

        if isinstance(value, (str, int, bool)) or value is None:
            return value

        return str(value)

    @staticmethod
    def _normalize_task_type(
        task_type: Optional[str],
    ) -> Optional[str]:

        if task_type is None:
            return None

        if not isinstance(task_type, str):
            raise ModelEvaluationError(
                "task_type must be a string."
            )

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
            raise ModelEvaluationError(
                f"Unsupported task_type: {task_type}. "
                f"Supported tasks: {sorted(ModelEvaluator.SUPPORTED_TASKS)}"
            )

        return aliases[task]

    @staticmethod
    def _prepare_labels(
        labels: np.ndarray,
        name: str,
    ) -> np.ndarray:

        labels = np.asarray(labels)

        if labels.ndim == 0:
            raise ModelEvaluationError(
                f"{name} must contain one label per sample."
            )

        if labels.ndim == 2 and labels.shape[1] > 1:
            if not np.issubdtype(labels.dtype, np.number):
                raise ModelEvaluationError(
                    f"{name} must contain numeric one-hot labels."
                )

            if not np.all(np.isfinite(labels)):
                raise ModelEvaluationError(
                    f"{name} contains NaN or infinite values."
                )

            labels = np.argmax(labels, axis=1)

        elif labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels.reshape(-1)

        elif labels.ndim > 2:
            raise ModelEvaluationError(
                f"{name} must be sparse labels or a 2D one-hot array."
            )

        if not np.issubdtype(labels.dtype, np.number):
            raise ModelEvaluationError(
                f"{name} must contain numeric labels."
            )

        if not np.all(np.isfinite(labels)):
            raise ModelEvaluationError(
                f"{name} contains NaN or infinite values."
            )

        return labels.reshape(-1)

    @staticmethod
    def _prepare_regression_values(
        values: np.ndarray,
        name: str,
    ) -> np.ndarray:

        values = np.asarray(values)

        if values.ndim == 0:
            raise ModelEvaluationError(
                f"{name} must contain one or more samples."
            )

        if values.ndim > 2:
            raise ModelEvaluationError(
                f"{name} must be a 1D or 2D regression array."
            )

        if not np.issubdtype(values.dtype, np.number):
            raise ModelEvaluationError(
                f"{name} must contain numeric values."
            )

        if not np.all(np.isfinite(values)):
            raise ModelEvaluationError(
                f"{name} contains NaN or infinite values."
            )

        return values.astype(np.float64)

    def _predict(
        self,
        model: tf.keras.Model,
        X: Any,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:

        if not isinstance(model, tf.keras.Model):
            raise ModelEvaluationError(
                "model must be a TensorFlow/Keras model."
            )

        try:
            predictions = model.predict(
                X,
                batch_size=batch_size or self.batch_size,
                verbose=self.verbose,
            )

            if isinstance(predictions, (list, tuple)):
                if len(predictions) != 1:
                    raise ModelEvaluationError(
                        "Multi-output models are not supported."
                    )
                predictions = predictions[0]

            if isinstance(predictions, dict):
                raise ModelEvaluationError(
                    "Dictionary/multi-output predictions are not supported."
                )

            predictions = np.asarray(predictions)

            if predictions.size == 0:
                raise ModelEvaluationError(
                    "The model returned empty predictions."
                )

            if not np.issubdtype(predictions.dtype, np.number):
                raise ModelEvaluationError(
                    "Model predictions must be numeric."
                )

            if not np.all(np.isfinite(predictions)):
                raise ModelEvaluationError(
                    "The model returned NaN or infinite predictions."
                )

            if predictions.ndim == 0:
                raise ModelEvaluationError(
                    "Model predictions must contain a sample dimension."
                )

            return predictions

        except ModelEvaluationError:
            raise

        except Exception as exc:
            raise ModelEvaluationError(
                f"Model prediction failed: {exc}"
            ) from exc

    @staticmethod
    def _infer_task_type(
        y_true: np.ndarray,
        predictions: np.ndarray,
    ) -> str:

        if predictions.ndim == 2 and predictions.shape[1] > 1:
            return "multiclass_classification"

        if predictions.ndim == 1 or (
            predictions.ndim == 2 and predictions.shape[1] == 1
        ):
            unique_values = np.unique(y_true)

            if (
                len(unique_values) <= 2
                and np.all(np.isin(unique_values, [0, 1]))
            ):
                return "binary_classification"

            return "regression"

        return "regression"

    def _evaluate_classification(
        self,
        y_true: np.ndarray,
        predictions: np.ndarray,
        task_type: str,
        class_names: Optional[list[str]] = None,
    ) -> dict[str, Any]:

        y_true = self._prepare_labels(y_true, "y_true")
        predictions = np.asarray(predictions)

        # Validate predictions before any probability comparisons.
        if not np.issubdtype(predictions.dtype, np.number):
            raise ModelEvaluationError(
                "Classification predictions must be numeric."
            )

        if not np.all(np.isfinite(predictions)):
            raise ModelEvaluationError(
                "Classification predictions contain NaN or infinite values."
            )

        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        if predictions.ndim != 2:
            raise ModelEvaluationError(
                "Classification predictions must be a 1D or 2D array."
            )

        if len(y_true) != len(predictions):
            raise ModelEvaluationError(
                "Number of predictions does not match number of labels."
            )

        if class_names is not None:
            if not isinstance(class_names, (list, tuple)):
                raise ModelEvaluationError(
                    "class_names must be a list or tuple."
                )

        if task_type == "binary_classification":

            if predictions.shape[1] != 1:
                if predictions.shape[1] == 2:
                    probabilities = predictions[:, 1]
                else:
                    raise ModelEvaluationError(
                        "Binary classification requires one output "
                        "or two class-probability outputs."
                    )
            else:
                probabilities = predictions[:, 0]

            if not np.all(np.isin(np.unique(y_true), [0, 1])):
                raise ModelEvaluationError(
                    "Binary classification labels must be encoded as 0 and 1."
                )

            if (
                np.any(probabilities < 0)
                or np.any(probabilities > 1)
            ):
                raise ModelEvaluationError(
                    "Binary predictions must be probabilities between 0 and 1."
                )

            y_pred = (
                probabilities >= self.threshold
            ).astype(int)

            y_true = y_true.astype(int)

            labels = [0, 1]

            target_names = (
                [str(name) for name in class_names]
                if class_names is not None
                else ["0", "1"]
            )

            if len(target_names) != 2:
                raise ModelEvaluationError(
                    "Binary classification requires exactly two class_names."
                )

            probability_output = np.column_stack(
                [1.0 - probabilities, probabilities]
            )

        else:

            if predictions.shape[1] < 2:
                raise ModelEvaluationError(
                    "Multiclass classification requires at least 2 output units."
                )

            if (
                np.any(predictions < 0)
                or np.any(predictions > 1)
            ):
                raise ModelEvaluationError(
                    "Multiclass predictions must be probabilities "
                    "between 0 and 1."
                )

            y_pred = np.argmax(predictions, axis=1)

            if not np.all(
                np.isin(
                    y_true,
                    np.arange(predictions.shape[1]),
                )
            ):
                raise ModelEvaluationError(
                    "Multiclass labels must be encoded as integers "
                    "from 0 to number_of_classes - 1."
                )

            y_true = y_true.astype(int)

            labels = list(range(predictions.shape[1]))

            target_names = (
                [str(name) for name in class_names]
                if class_names is not None
                else [str(i) for i in labels]
            )

            if len(target_names) != len(labels):
                raise ModelEvaluationError(
                    "class_names count must match model output classes."
                )

            probability_output = predictions

        accuracy = accuracy_score(y_true, y_pred)

        precision_macro = precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=self.zero_division,
        )

        recall_macro = recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=self.zero_division,
        )

        f1_macro = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=self.zero_division,
        )

        precision_weighted = precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=self.zero_division,
        )

        recall_weighted = recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=self.zero_division,
        )

        f1_weighted = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=self.zero_division,
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=self.zero_division,
        )

        return {
            "task_type": task_type,
            "metrics": {
                "accuracy": float(accuracy),
                "precision_macro": float(precision_macro),
                "recall_macro": float(recall_macro),
                "f1_macro": float(f1_macro),
                "precision_weighted": float(precision_weighted),
                "recall_weighted": float(recall_weighted),
                "f1_weighted": float(f1_weighted),
            },
            "confusion_matrix": matrix.tolist(),
            "classification_report": self._json_safe(report),
            "class_names": target_names,
            "number_of_samples": int(len(y_true)),
            "predictions": y_pred.tolist(),
            "actual_values": y_true.tolist(),
            "probabilities": probability_output.tolist(),
        }

    def _evaluate_regression(
        self,
        y_true: np.ndarray,
        predictions: np.ndarray,
    ) -> dict[str, Any]:

        y_true = self._prepare_regression_values(
            y_true, "y_true"
        )

        predictions = self._prepare_regression_values(
            predictions, "predictions"
        )

        if y_true.shape != predictions.shape:

            if (
                y_true.ndim == 1
                and predictions.ndim == 2
                and predictions.shape[1] == 1
            ):
                predictions = predictions.reshape(-1)

            elif (
                predictions.ndim == 1
                and y_true.ndim == 2
                and y_true.shape[1] == 1
            ):
                y_true = y_true.reshape(-1)

        if y_true.shape != predictions.shape:
            raise ModelEvaluationError(
                f"Regression shape mismatch: "
                f"y_true={y_true.shape}, predictions={predictions.shape}"
            )

        mae = mean_absolute_error(y_true, predictions)
        mse = mean_squared_error(y_true, predictions)
        rmse = float(np.sqrt(mse))

        r2 = (
            r2_score(y_true, predictions)
            if len(y_true) >= 2
            else None
        )

        return {
            "task_type": "regression",
            "metrics": {
                "mae": float(mae),
                "mse": float(mse),
                "rmse": rmse,
                "r2_score": (
                    float(r2) if r2 is not None else None
                ),
            },
            "number_of_samples": int(len(y_true)),
            "predictions": predictions.tolist(),
            "actual_values": y_true.tolist(),
            "residuals": (y_true - predictions).tolist(),
        }

    def evaluate(
        self,
        model: tf.keras.Model,
        X_test: Any,
        y_test: Any,
        task_type: Optional[str] = None,
        class_names: Optional[list[str]] = None,
        batch_size: Optional[int] = None,
    ) -> dict[str, Any]:

        start_time = time.perf_counter()

        try:
            if batch_size is not None:
                batch_size = self._validate_positive_integer(
                    batch_size, "batch_size"
                )

            normalized_task = self._normalize_task_type(task_type)

            y_true = self._to_numpy(y_test, "y_test")

            predictions = self._predict(
                model,
                X_test,
                batch_size=batch_size,
            )

            if len(y_true) != len(predictions):
                raise ModelEvaluationError(
                    "Number of test samples does not match "
                    "number of model predictions."
                )

            if normalized_task is None:
                normalized_task = self._infer_task_type(
                    y_true,
                    predictions,
                )

            if normalized_task == "regression":
                result = self._evaluate_regression(
                    y_true,
                    predictions,
                )
            else:
                result = self._evaluate_classification(
                    y_true,
                    predictions,
                    normalized_task,
                    class_names=class_names,
                )

            result["evaluation_time_seconds"] = float(
                time.perf_counter() - start_time
            )
            result["status"] = "success"

            return self._json_safe(result)

        except ModelEvaluationError:
            raise

        except Exception as exc:
            raise ModelEvaluationError(
                f"Model evaluation failed: {exc}"
            ) from exc

    def evaluate_from_predictions(
        self,
        y_true: Any,
        predictions: Any,
        task_type: str,
        class_names: Optional[list[str]] = None,
    ) -> dict[str, Any]:

        start_time = time.perf_counter()

        try:
            task = self._normalize_task_type(task_type)

            y_true = self._to_numpy(y_true, "y_true")
            predictions = self._to_numpy(
                predictions, "predictions"
            )

            if len(y_true) != len(predictions):
                raise ModelEvaluationError(
                    "Number of predictions does not match number of labels."
                )

            if task == "regression":
                result = self._evaluate_regression(
                    y_true,
                    predictions,
                )
            else:
                result = self._evaluate_classification(
                    y_true,
                    predictions,
                    task,
                    class_names=class_names,
                )

            result["evaluation_time_seconds"] = float(
                time.perf_counter() - start_time
            )
            result["status"] = "success"

            return self._json_safe(result)

        except ModelEvaluationError:
            raise

        except Exception as exc:
            raise ModelEvaluationError(
                f"Evaluation from predictions failed: {exc}"
            ) from exc

    def generate_report(
        self,
        evaluation_results: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(evaluation_results, dict):
            raise ModelEvaluationError(
                "evaluation_results must be a dictionary."
            )

        if evaluation_results.get("status") != "success":
            raise ModelEvaluationError(
                "Cannot generate a report from unsuccessful evaluation results."
            )

        task_type = evaluation_results.get("task_type")
        metrics = evaluation_results.get("metrics")

        if not isinstance(metrics, dict):
            raise ModelEvaluationError(
                "Evaluation results do not contain valid metrics."
            )

        return self._json_safe({
            "report_title": "Deep Learning Model Evaluation Report",
            "task_type": task_type,
            "number_of_samples": evaluation_results.get(
                "number_of_samples"
            ),
            "metrics": metrics,
            "confusion_matrix": evaluation_results.get(
                "confusion_matrix"
            ),
            "classification_report": evaluation_results.get(
                "classification_report"
            ),
            "class_names": evaluation_results.get("class_names"),
            "evaluation_time_seconds": evaluation_results.get(
                "evaluation_time_seconds"
            ),
            "status": "success",
        })


DeepLearningModelEvaluator = ModelEvaluator


def evaluate_model(
    model: tf.keras.Model,
    X_test: Any,
    y_test: Any,
    task_type: Optional[str] = None,
    **kwargs: Any,
) -> dict[str, Any]:

    evaluator_options = {}

    if "batch_size" in kwargs:
        evaluator_options["batch_size"] = kwargs.pop("batch_size")

    if "threshold" in kwargs:
        evaluator_options["threshold"] = kwargs.pop("threshold")

    if "verbose" in kwargs:
        evaluator_options["verbose"] = kwargs.pop("verbose")

    if "zero_division" in kwargs:
        evaluator_options["zero_division"] = kwargs.pop("zero_division")

    if kwargs:
        raise ModelEvaluationError(
            f"Unexpected arguments: {sorted(kwargs.keys())}"
        )

    evaluator = ModelEvaluator(**evaluator_options)

    return evaluator.evaluate(
        model=model,
        X_test=X_test,
        y_test=y_test,
        task_type=task_type,
    )


__all__ = [
    "ModelEvaluationError",
    "ModelEvaluator",
    "DeepLearningModelEvaluator",
    "evaluate_model",
]
