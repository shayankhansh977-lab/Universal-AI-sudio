"""
Universal AI Studio
Deep Learning Engine - ANN Model Builder

Supports:
- Binary Classification
- Multiclass Classification
- Regression

Framework:
- TensorFlow
- Keras
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import tensorflow as tf


class ANNModelError(Exception):
    """Raised when ANN model configuration is invalid."""


class ANNModelBuilder:
    """Automatically builds CPU-friendly ANN models for tabular datasets."""

    SUPPORTED_TASKS = {
        "binary_classification",
        "multiclass_classification",
        "regression",
    }

    SUPPORTED_OPTIMIZERS = {
        "adam",
        "rmsprop",
        "sgd",
    }

    @staticmethod
    def _normalize_task(task_type: str) -> str:
        if not isinstance(task_type, str):
            raise ANNModelError("task_type must be a string.")

        task = task_type.strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "classification": "binary_classification",
            "binary": "binary_classification",
            "binary_classification": "binary_classification",
            "multiclass": "multiclass_classification",
            "multi_class": "multiclass_classification",
            "multiclass_classification": "multiclass_classification",
            "regression": "regression",
        }

        task = aliases.get(task, task)

        if task not in ANNModelBuilder.SUPPORTED_TASKS:
            raise ANNModelError(
                f"Unsupported task_type: {task_type}. "
                f"Supported tasks: {sorted(ANNModelBuilder.SUPPORTED_TASKS)}"
            )

        return task

    @staticmethod
    def get_default_architecture(
        input_dim: int,
        sample_count: Optional[int] = None,
    ) -> List[int]:
        """
        Select a conservative architecture based on dataset dimensions.

        Returns a list containing the number of neurons per hidden layer.
        """

        if isinstance(input_dim, bool) or not isinstance(input_dim, int):
            raise ANNModelError("input_dim must be a positive integer.")

        if input_dim <= 0:
            raise ANNModelError("input_dim must be greater than zero.")

        if sample_count is not None:
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count <= 0
            ):
                raise ANNModelError("sample_count must be a positive integer.")

        # Small, CPU-friendly default architecture.
        base_units = min(128, max(32, input_dim * 2))

        if sample_count is not None and sample_count < 500:
            return [min(base_units, 64), 32]

        if input_dim <= 8:
            return [base_units, 32]

        if input_dim <= 50:
            return [base_units, max(16, base_units // 2)]

        return [128, 64, 32]

    @staticmethod
    def _validate_hidden_layers(hidden_layers: Any) -> List[int]:
        if not isinstance(hidden_layers, (list, tuple)) or not hidden_layers:
            raise ANNModelError(
                "hidden_layers must be a non-empty list of positive integers."
            )

        validated = []

        for units in hidden_layers:
            if (
                isinstance(units, bool)
                or not isinstance(units, int)
                or units <= 0
            ):
                raise ANNModelError(
                    "Every hidden layer size must be a positive integer."
                )

            if units > 2048:
                raise ANNModelError(
                    "Hidden layer sizes above 2048 are not supported."
                )

            validated.append(units)

        if len(validated) > 5:
            raise ANNModelError(
                "A maximum of 5 hidden layers is supported."
            )

        return validated

    @staticmethod
    def _build_optimizer(
        optimizer_name: str,
        learning_rate: float,
    ) -> tf.keras.optimizers.Optimizer:

        if not isinstance(optimizer_name, str):
            raise ANNModelError("optimizer must be a string.")

        optimizer_name = optimizer_name.strip().lower()

        if optimizer_name not in ANNModelBuilder.SUPPORTED_OPTIMIZERS:
            raise ANNModelError(
                f"Unsupported optimizer: {optimizer_name}. "
                f"Choose from {sorted(ANNModelBuilder.SUPPORTED_OPTIMIZERS)}."
            )

        if isinstance(learning_rate, bool):
            raise ANNModelError("learning_rate must be a positive number.")

        try:
            learning_rate = float(learning_rate)
        except (TypeError, ValueError):
            raise ANNModelError("learning_rate must be a positive number.")

        if learning_rate <= 0:
            raise ANNModelError("learning_rate must be greater than zero.")

        if learning_rate > 1:
            raise ANNModelError("learning_rate must not exceed 1.")

        optimizer_classes = {
            "adam": tf.keras.optimizers.Adam,
            "rmsprop": tf.keras.optimizers.RMSprop,
            "sgd": tf.keras.optimizers.SGD,
        }

        return optimizer_classes[optimizer_name](
            learning_rate=learning_rate
        )

    @classmethod
    def build_model(
        cls,
        input_dim: int,
        task_type: str,
        num_classes: Optional[int] = None,
        sample_count: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> tf.keras.Model:
        """
        Build and compile an ANN model.

        Args:
            input_dim:
                Number of input features after preprocessing.

            task_type:
                binary_classification,
                multiclass_classification,
                or regression.

            num_classes:
                Number of classes for classification.
                Binary classification requires 2.
                Multiclass classification requires 3 or more.

            sample_count:
                Number of training samples, used for automatic
                architecture selection.

            config:
                Optional advanced configuration.

        Returns:
            A compiled TensorFlow Keras model.
        """

        if isinstance(input_dim, bool) or not isinstance(input_dim, int):
            raise ANNModelError("input_dim must be a positive integer.")

        if input_dim <= 0:
            raise ANNModelError("input_dim must be greater than zero.")

        task = cls._normalize_task(task_type)

        if sample_count is not None:
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count <= 0
            ):
                raise ANNModelError("sample_count must be a positive integer.")

        if task in {"binary_classification", "multiclass_classification"}:
            if (
                isinstance(num_classes, bool)
                or not isinstance(num_classes, int)
            ):
                raise ANNModelError(
                    "num_classes must be provided as an integer for classification."
                )

            if task == "binary_classification" and num_classes != 2:
                raise ANNModelError(
                    "Binary classification requires num_classes=2."
                )

            if task == "multiclass_classification" and num_classes < 3:
                raise ANNModelError(
                    "Multiclass classification requires at least 3 classes."
                )

        config = config or {}

        if not isinstance(config, dict):
            raise ANNModelError("config must be a dictionary.")

        hidden_layers = config.get(
            "hidden_layers",
            cls.get_default_architecture(input_dim, sample_count),
        )

        hidden_layers = cls._validate_hidden_layers(hidden_layers)

        dropout = config.get("dropout", 0.2)

        if isinstance(dropout, bool):
            raise ANNModelError("dropout must be between 0 and 1.")

        try:
            dropout = float(dropout)
        except (TypeError, ValueError):
            raise ANNModelError("dropout must be between 0 and 1.")

        if not 0 <= dropout < 1:
            raise ANNModelError("dropout must be between 0 and 1.")

        activation = config.get("activation", "relu")

        if not isinstance(activation, str) or not activation.strip():
            raise ANNModelError("activation must be a non-empty string.")

        activation = activation.strip().lower()

        batch_normalization = config.get("batch_normalization", False)

        if not isinstance(batch_normalization, bool):
            raise ANNModelError("batch_normalization must be True or False.")

        l2_value = config.get("l2", 0.0)

        if isinstance(l2_value, bool):
            raise ANNModelError("l2 must be a non-negative number.")

        try:
            l2_value = float(l2_value)
        except (TypeError, ValueError):
            raise ANNModelError("l2 must be a non-negative number.")

        if l2_value < 0:
            raise ANNModelError("l2 cannot be negative.")

        optimizer_name = config.get("optimizer", "adam")
        learning_rate = config.get("learning_rate", 0.001)

        optimizer = cls._build_optimizer(
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
        )

        regularizer = (
            tf.keras.regularizers.l2(l2_value)
            if l2_value > 0
            else None
        )

        # Input layer.
        inputs = tf.keras.Input(
            shape=(input_dim,),
            dtype=tf.float32,
            name="tabular_input",
        )

        x = inputs

        # Automatically configured hidden layers.
        for index, units in enumerate(hidden_layers, start=1):

            x = tf.keras.layers.Dense(
                units,
                activation=None if batch_normalization else activation,
                kernel_regularizer=regularizer,
                use_bias=not batch_normalization,
                name=f"hidden_dense_{index}",
            )(x)

            if batch_normalization:
                x = tf.keras.layers.BatchNormalization(
                    name=f"batch_norm_{index}"
                )(x)

                x = tf.keras.layers.Activation(
                    activation,
                    name=f"activation_{index}",
                )(x)

            if dropout > 0:
                x = tf.keras.layers.Dropout(
                    dropout,
                    name=f"dropout_{index}",
                )(x)

        # Task-specific output layer and loss.
        if task == "binary_classification":

            outputs = tf.keras.layers.Dense(
                1,
                activation="sigmoid",
                name="prediction",
            )(x)

            loss = "binary_crossentropy"

            metrics = [
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ]

        elif task == "multiclass_classification":

            outputs = tf.keras.layers.Dense(
                num_classes,
                activation="softmax",
                name="prediction",
            )(x)

            loss = "sparse_categorical_crossentropy"

            metrics = [
                tf.keras.metrics.SparseCategoricalAccuracy(
                    name="accuracy"
                )
            ]

        else:

            outputs = tf.keras.layers.Dense(
                1,
                activation="linear",
                name="prediction",
            )(x)

            loss = "mse"

            metrics = [
                tf.keras.metrics.MeanAbsoluteError(name="mae"),
                tf.keras.metrics.RootMeanSquaredError(name="rmse"),
                tf.keras.metrics.MeanSquaredError(name="mse"),
            ]

        model = tf.keras.Model(
            inputs=inputs,
            outputs=outputs,
            name=f"universal_ann_{task}",
        )

        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
        )

        # Store configuration for later reporting and export.
        model.ann_config = {
            "model_type": "ANN",
            "framework": "TensorFlow/Keras",
            "task_type": task,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "sample_count": sample_count,
            "hidden_layers": hidden_layers,
            "activation": activation,
            "dropout": dropout,
            "batch_normalization": batch_normalization,
            "l2": l2_value,
            "optimizer": optimizer_name,
            "learning_rate": float(learning_rate),
            "loss": loss,
        }

        return model


def build_ann_model(
    input_dim: int,
    task_type: str,
    num_classes: Optional[int] = None,
    sample_count: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
) -> tf.keras.Model:
    """Convenience function for building an ANN model."""

    return ANNModelBuilder.build_model(
        input_dim=input_dim,
        task_type=task_type,
        num_classes=num_classes,
        sample_count=sample_count,
        config=config,
    )