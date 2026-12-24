
"""
Universal AI Studio - Deep Learning Training Manager

Centralized TensorFlow/Keras training manager for:
- ANN models
- CNN models
- Transfer Learning models

Features:
- Early stopping
- Best model checkpointing
- Learning rate reduction
- Validation support
- Custom callbacks
- Training history and metrics
- Training duration tracking
- NumPy arrays and tf.data.Dataset support
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import tensorflow as tf


# ============================================================
# EXCEPTIONS
# ============================================================

class TrainingError(Exception):
    """Raised when a deep learning training operation fails."""


# ============================================================
# TRAINING RESULT
# ============================================================

@dataclass
class TrainingResult:
    """Stores the complete result of a training operation."""

    model: tf.keras.Model
    history: Dict[str, List[float]]
    final_metrics: Dict[str, float]
    best_epoch: Optional[int]
    epochs_completed: int
    training_time_seconds: float
    checkpoint_path: Optional[str]
    monitor: str
    best_monitor_value: Optional[float]

    @property
    def accuracy(self) -> Optional[float]:
        for key in ("accuracy", "sparse_categorical_accuracy"):
            if key in self.final_metrics:
                return self.final_metrics[key]
        return None

    @property
    def val_accuracy(self) -> Optional[float]:
        for key in (
            "val_accuracy",
            "val_sparse_categorical_accuracy",
        ):
            if key in self.final_metrics:
                return self.final_metrics[key]
        return None

    @property
    def loss(self) -> Optional[float]:
        return self.final_metrics.get("loss")

    @property
    def val_loss(self) -> Optional[float]:
        return self.final_metrics.get("val_loss")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "history": self.history,
            "final_metrics": self.final_metrics,
            "best_epoch": self.best_epoch,
            "epochs_completed": self.epochs_completed,
            "training_time_seconds": self.training_time_seconds,
            "checkpoint_path": self.checkpoint_path,
            "monitor": self.monitor,
            "best_monitor_value": self.best_monitor_value,
            "accuracy": self.accuracy,
            "val_accuracy": self.val_accuracy,
            "loss": self.loss,
            "val_loss": self.val_loss,
        }


# ============================================================
# TRAINING MANAGER
# ============================================================

class DeepLearningTrainer:
    """Centralized trainer for all TensorFlow/Keras models."""

    def __init__(
        self,
        default_epochs: int = 30,
        default_batch_size: int = 32,
        early_stopping_patience: int = 7,
        reduce_lr_patience: int = 3,
        reduce_lr_factor: float = 0.5,
        min_learning_rate: float = 1e-7,
        min_delta: float = 0.0001,
        restore_best_weights: bool = True,
        verbose: int = 1,
    ):
        self.default_epochs = default_epochs
        self.default_batch_size = default_batch_size
        self.early_stopping_patience = early_stopping_patience
        self.reduce_lr_patience = reduce_lr_patience
        self.reduce_lr_factor = reduce_lr_factor
        self.min_learning_rate = min_learning_rate
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose

        self._validate_settings()

    # --------------------------------------------------------
    # CONFIGURATION VALIDATION
    # --------------------------------------------------------

    def _validate_settings(self) -> None:

        if (
            isinstance(self.default_epochs, bool)
            or not isinstance(self.default_epochs, int)
            or self.default_epochs < 1
        ):
            raise TrainingError(
                "default_epochs must be a positive integer."
            )

        if (
            isinstance(self.default_batch_size, bool)
            or not isinstance(self.default_batch_size, int)
            or self.default_batch_size < 1
        ):
            raise TrainingError(
                "default_batch_size must be a positive integer."
            )

        if (
            isinstance(self.early_stopping_patience, bool)
            or not isinstance(self.early_stopping_patience, int)
            or self.early_stopping_patience < 0
        ):
            raise TrainingError(
                "early_stopping_patience must be a non-negative integer."
            )

        if (
            isinstance(self.reduce_lr_patience, bool)
            or not isinstance(self.reduce_lr_patience, int)
            or self.reduce_lr_patience < 0
        ):
            raise TrainingError(
                "reduce_lr_patience must be a non-negative integer."
            )

        if (
            isinstance(self.reduce_lr_factor, bool)
            or not isinstance(self.reduce_lr_factor, (int, float))
            or not 0.0 < self.reduce_lr_factor < 1.0
        ):
            raise TrainingError(
                "reduce_lr_factor must be between 0 and 1."
            )

        if (
            isinstance(self.min_learning_rate, bool)
            or not isinstance(self.min_learning_rate, (int, float))
            or self.min_learning_rate <= 0
        ):
            raise TrainingError(
                "min_learning_rate must be greater than zero."
            )

        if (
            isinstance(self.min_delta, bool)
            or not isinstance(self.min_delta, (int, float))
            or self.min_delta < 0
        ):
            raise TrainingError(
                "min_delta cannot be negative."
            )

        if self.verbose not in (0, 1, 2):
            raise TrainingError(
                "verbose must be 0, 1, or 2."
            )

    # --------------------------------------------------------
    # MODEL VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _validate_model(model: tf.keras.Model) -> None:

        if not isinstance(model, tf.keras.Model):
            raise TrainingError(
                "model must be a TensorFlow/Keras Model."
            )

        if getattr(model, "optimizer", None) is None:
            raise TrainingError(
                "Model is not compiled. Compile the model before training."
            )

        if getattr(model, "loss", None) is None:
            raise TrainingError(
                "Model does not have a configured loss function."
            )

    # --------------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _validate_training_data(
        train_data: Any,
        train_labels: Optional[Any],
    ) -> None:

        if train_data is None:
            raise TrainingError(
                "Training data cannot be None."
            )

        if train_labels is not None:
            x_shape = getattr(train_data, "shape", None)
            y_shape = getattr(train_labels, "shape", None)

            if x_shape is not None and y_shape is not None:

                if len(x_shape) == 0 or len(y_shape) == 0:
                    raise TrainingError(
                        "Training features and labels must have a sample dimension."
                    )

                if x_shape[0] != y_shape[0]:
                    raise TrainingError(
                        "Training features and labels have different sample counts."
                    )

                if x_shape[0] == 0:
                    raise TrainingError(
                        "Training dataset is empty."
                    )

    @staticmethod
    def _validate_validation_data(
        validation_data: Optional[Any],
    ) -> None:

        if validation_data is None:
            return

        if isinstance(validation_data, tuple):

            if len(validation_data) not in (2, 3):
                raise TrainingError(
                    "validation_data must contain (X, y) or (X, y, sample_weight)."
                )

            x_val = validation_data[0]
            y_val = validation_data[1]

            x_shape = getattr(x_val, "shape", None)
            y_shape = getattr(y_val, "shape", None)

            if x_shape is not None and y_shape is not None:

                if len(x_shape) == 0 or len(y_shape) == 0:
                    raise TrainingError(
                        "Validation features and labels must have a sample dimension."
                    )

                if x_shape[0] != y_shape[0]:
                    raise TrainingError(
                        "Validation features and labels have different sample counts."
                    )

                if x_shape[0] == 0:
                    raise TrainingError(
                        "Validation dataset is empty."
                    )

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    @staticmethod
    def get_model_info(model: tf.keras.Model) -> Dict[str, Any]:

        if hasattr(model, "ann_config"):
            model_type = "ANN"
            metadata = model.ann_config

        elif hasattr(model, "cnn_config"):
            model_type = "CNN"
            metadata = model.cnn_config

        elif hasattr(model, "transfer_config"):
            model_type = "Transfer Learning"
            metadata = model.transfer_config

        else:
            model_type = "Custom Keras Model"
            metadata = {}

        return {
            "model_type": model_type,
            "model_name": model.name,
            "framework": "TensorFlow/Keras",
            "input_shape": str(model.input_shape),
            "output_shape": str(model.output_shape),
            "total_parameters": int(model.count_params()),
            "trainable_parameters": int(
                sum(
                    int(np.prod(variable.shape))
                    for variable in model.trainable_variables
                )
            ),
            "metadata": dict(metadata),
        }

    # --------------------------------------------------------
    # CALLBACKS
    # --------------------------------------------------------

    def _build_callbacks(
        self,
        monitor: str,
        checkpoint_path: Optional[str] = None,
        custom_callbacks: Optional[
            Sequence[tf.keras.callbacks.Callback]
        ] = None,
        early_stopping: bool = True,
        reduce_lr: bool = True,
        save_best_model: bool = True,
        mode: str = "auto",
    ) -> tuple:

        callbacks = []
        early_stopping_callback = None
        checkpoint_callback = None

        if mode not in ("auto", "min", "max"):
            raise TrainingError(
                "mode must be 'auto', 'min', or 'max'."
            )

        if early_stopping and self.early_stopping_patience > 0:

            early_stopping_callback = (
                tf.keras.callbacks.EarlyStopping(
                    monitor=monitor,
                    patience=self.early_stopping_patience,
                    min_delta=self.min_delta,
                    restore_best_weights=self.restore_best_weights,
                    mode=mode,
                    verbose=self.verbose,
                )
            )

            callbacks.append(early_stopping_callback)

        if reduce_lr and self.reduce_lr_patience > 0:

            callbacks.append(
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor=monitor,
                    factor=self.reduce_lr_factor,
                    patience=self.reduce_lr_patience,
                    min_lr=self.min_learning_rate,
                    min_delta=self.min_delta,
                    mode=mode,
                    verbose=self.verbose,
                )
            )

        if save_best_model and checkpoint_path:

            checkpoint_file = Path(checkpoint_path)

            if checkpoint_file.suffix.lower() not in (".keras", ".h5"):

                checkpoint_file = checkpoint_file.with_name(
                    checkpoint_file.name + ".keras"
                )

            checkpoint_file.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            checkpoint_path = str(checkpoint_file)

            checkpoint_callback = (
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path,
                    monitor=monitor,
                    save_best_only=True,
                    save_weights_only=False,
                    mode=mode,
                    verbose=self.verbose,
                )
            )

            callbacks.append(checkpoint_callback)

        if custom_callbacks is not None:

            for callback in custom_callbacks:

                if not isinstance(
                    callback,
                    tf.keras.callbacks.Callback,
                ):
                    raise TrainingError(
                        "Every custom callback must be a Keras Callback."
                    )

                callbacks.append(callback)

        return (
            callbacks,
            early_stopping_callback,
            checkpoint_callback,
            checkpoint_path,
        )

    # --------------------------------------------------------
    # HISTORY PROCESSING
    # --------------------------------------------------------

    @staticmethod
    def _convert_history(
        history: tf.keras.callbacks.History,
    ) -> Dict[str, List[float]]:

        result = {}

        for metric_name, values in history.history.items():

            converted = []

            for value in values:

                try:
                    converted.append(float(value))
                except (TypeError, ValueError):
                    continue

            result[metric_name] = converted

        return result

    @staticmethod
    def _get_best_epoch(
        history: Dict[str, List[float]],
        monitor: str,
        mode: str,
        early_stopping_callback: Optional[
            tf.keras.callbacks.EarlyStopping
        ],
    ) -> Optional[int]:

        if early_stopping_callback is not None:

            best_epoch = getattr(
                early_stopping_callback,
                "best_epoch",
                None,
            )

            if best_epoch is not None:
                return int(best_epoch) + 1

        values = history.get(monitor)

        if not values:
            return None

        if mode == "max":
            index = int(np.argmax(values))

        elif mode == "min":
            index = int(np.argmin(values))

        else:

            if "acc" in monitor.lower():
                index = int(np.argmax(values))
            else:
                index = int(np.argmin(values))

        return index + 1

    @staticmethod
    def _get_best_value(
        history: Dict[str, List[float]],
        monitor: str,
        mode: str,
    ) -> Optional[float]:

        values = history.get(monitor)

        if not values:
            return None

        if mode == "max":
            return float(max(values))

        if mode == "min":
            return float(min(values))

        if "acc" in monitor.lower():
            return float(max(values))

        return float(min(values))

    # --------------------------------------------------------
    # MAIN TRAINING METHOD
    # --------------------------------------------------------

    def train(
        self,
        model: tf.keras.Model,
        train_data: Any,
        train_labels: Optional[Any] = None,
        validation_data: Optional[Any] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        validation_split: float = 0.0,
        checkpoint_path: Optional[Union[str, Path]] = None,
        early_stopping: bool = True,
        reduce_lr: bool = True,
        save_best_model: bool = True,
        monitor: Optional[str] = None,
        mode: str = "auto",
        callbacks: Optional[
            Sequence[tf.keras.callbacks.Callback]
        ] = None,
        verbose: Optional[int] = None,
        **fit_kwargs: Any,
    ) -> TrainingResult:

        self._validate_model(model)

        self._validate_training_data(
            train_data,
            train_labels,
        )

        self._validate_validation_data(validation_data)

        epochs = (
            self.default_epochs
            if epochs is None
            else epochs
        )

        batch_size = (
            self.default_batch_size
            if batch_size is None
            else batch_size
        )

        verbose = (
            self.verbose
            if verbose is None
            else verbose
        )

        if (
            isinstance(epochs, bool)
            or not isinstance(epochs, int)
            or epochs < 1
        ):
            raise TrainingError(
                "epochs must be a positive integer."
            )

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise TrainingError(
                "batch_size must be a positive integer."
            )

        if verbose not in (0, 1, 2):
            raise TrainingError(
                "verbose must be 0, 1, or 2."
            )

        if (
            isinstance(validation_split, bool)
            or not isinstance(validation_split, (int, float))
            or not 0.0 <= validation_split < 1.0
        ):
            raise TrainingError(
                "validation_split must be between 0 and 1."
            )

        if validation_data is not None and validation_split > 0:
            raise TrainingError(
                "Use validation_data or validation_split, not both."
            )

        is_tf_dataset = isinstance(
            train_data,
            tf.data.Dataset,
        )

        if validation_split > 0:

            if is_tf_dataset:
                raise TrainingError(
                    "validation_split is not supported for tf.data.Dataset. "
                    "Provide a separate validation dataset."
                )

            if train_labels is None:
                raise TrainingError(
                    "validation_split requires training labels."
                )

        default_monitor = (
            "val_loss"
            if validation_data is not None or validation_split > 0
            else "loss"
        )

        monitor = (
            default_monitor
            if monitor is None
            else monitor
        )

        if not isinstance(monitor, str) or not monitor.strip():
            raise TrainingError(
                "monitor must be a non-empty metric name."
            )

        monitor = monitor.strip()

        if mode not in ("auto", "min", "max"):
            raise TrainingError(
                "mode must be 'auto', 'min', or 'max'."
            )

        if checkpoint_path is not None:
            checkpoint_path = str(checkpoint_path)

        reserved_arguments = {
            "x",
            "y",
            "validation_data",
            "validation_split",
            "epochs",
            "batch_size",
            "callbacks",
            "verbose",
            "shuffle",
        }

        conflicts = reserved_arguments.intersection(
            fit_kwargs.keys()
        )

        if conflicts:
            raise TrainingError(
                "These fit arguments are controlled by the trainer: "
                + ", ".join(sorted(conflicts))
            )

        (
            training_callbacks,
            early_stopping_callback,
            checkpoint_callback,
            checkpoint_path,
        ) = self._build_callbacks(
            monitor=monitor,
            checkpoint_path=checkpoint_path,
            custom_callbacks=callbacks,
            early_stopping=early_stopping,
            reduce_lr=reduce_lr,
            save_best_model=save_best_model,
            mode=mode,
        )

        fit_arguments = {
            "x": train_data,
            "y": train_labels,
            "epochs": epochs,
            "callbacks": training_callbacks,
            "verbose": verbose,
            **fit_kwargs,
        }

        if is_tf_dataset:
            # tf.data pipelines handle shuffling themselves.
            # Explicitly disable Keras's default array shuffling.
            fit_arguments["shuffle"] = False

        else:
            fit_arguments["batch_size"] = batch_size

        if validation_data is not None:
            fit_arguments["validation_data"] = validation_data

        elif validation_split > 0:
            fit_arguments["validation_split"] = validation_split

        start_time = time.perf_counter()

        try:

            training_history = model.fit(
                **fit_arguments
            )

        except Exception as exc:

            raise TrainingError(
                f"Model training failed: {exc}"
            ) from exc

        training_time = time.perf_counter() - start_time

        history = self._convert_history(
            training_history
        )

        if not history or not history.get("loss"):
            raise TrainingError(
                "Training finished without producing a valid loss history."
            )

        final_metrics = {
            name: float(values[-1])
            for name, values in history.items()
            if values
        }

        best_epoch = self._get_best_epoch(
            history=history,
            monitor=monitor,
            mode=mode,
            early_stopping_callback=early_stopping_callback,
        )

        best_monitor_value = self._get_best_value(
            history=history,
            monitor=monitor,
            mode=mode,
        )

        checkpoint_result = (
            checkpoint_path
            if checkpoint_callback is not None
            else None
        )

        return TrainingResult(
            model=model,
            history=history,
            final_metrics=final_metrics,
            best_epoch=best_epoch,
            epochs_completed=len(history["loss"]),
            training_time_seconds=round(
                training_time,
                4,
            ),
            checkpoint_path=checkpoint_result,
            monitor=monitor,
            best_monitor_value=best_monitor_value,
        )

    # --------------------------------------------------------
    # CONVENIENCE TRAINING METHOD
    # --------------------------------------------------------

    def fit(
        self,
        model: tf.keras.Model,
        train_data: Any,
        train_labels: Optional[Any] = None,
        **kwargs: Any,
    ) -> TrainingResult:

        return self.train(
            model=model,
            train_data=train_data,
            train_labels=train_labels,
            **kwargs,
        )


# ============================================================
# SHORT ALIAS
# ============================================================

ModelTrainer = DeepLearningTrainer


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def train_model(
    model: tf.keras.Model,
    train_data: Any,
    train_labels: Optional[Any] = None,
    validation_data: Optional[Any] = None,
    epochs: int = 30,
    batch_size: int = 32,
    checkpoint_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> TrainingResult:

    trainer = DeepLearningTrainer(
        default_epochs=epochs,
        default_batch_size=batch_size,
    )

    return trainer.train(
        model=model,
        train_data=train_data,
        train_labels=train_labels,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        checkpoint_path=checkpoint_path,
        **kwargs,
    )


__all__ = [
    "TrainingError",
    "TrainingResult",
    "DeepLearningTrainer",
    "ModelTrainer",
    "train_model",
]
