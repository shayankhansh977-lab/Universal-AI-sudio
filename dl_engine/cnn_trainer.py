
"""
Universal AI Studio
Deep Learning Engine - CNN Model Builder

Features:
- Binary image classification
- Multiclass image classification
- Automatic CPU-friendly CNN architecture
- Configurable image dimensions
- Data augmentation
- Batch normalization
- Dropout
- L2 regularization
- Input validation
- Compatible with preprocessing images normalized to [0, 1]

Framework: TensorFlow / Keras
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import tensorflow as tf


class CNNModelError(Exception):
    """Raised when CNN configuration or input is invalid."""


class CNNModelBuilder:
    """Builds CNN models for image classification."""

    @staticmethod
    def _validate_image_size(image_size: Any) -> Tuple[int, int]:

        if isinstance(image_size, int) and not isinstance(image_size, bool):
            height = width = image_size

        elif isinstance(image_size, (tuple, list)) and len(image_size) == 2:
            height, width = image_size

        else:
            raise CNNModelError(
                "image_size must be an integer or (height, width)."
            )

        for value in (height, width):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 16
                or value > 2048
            ):
                raise CNNModelError(
                    "Image dimensions must be integers between 16 and 2048."
                )

        return height, width

    @staticmethod
    def _normalize_task(task_type: str) -> str:

        if not isinstance(task_type, str):
            raise CNNModelError("task_type must be a string.")

        task = task_type.strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "binary": "binary_classification",
            "classification": "binary_classification",
            "binary_classification": "binary_classification",
            "multiclass": "multiclass_classification",
            "multi_class": "multiclass_classification",
            "multiclass_classification": "multiclass_classification",
        }

        task = aliases.get(task, task)

        if task not in {
            "binary_classification",
            "multiclass_classification",
        }:
            raise CNNModelError(
                "CNN supports binary or multiclass classification."
            )

        return task

    @staticmethod
    def get_default_filters(
        image_size: Tuple[int, int],
        sample_count: Optional[int] = None,
    ) -> list[int]:
        """Choose a conservative CNN architecture automatically."""

        height, width = image_size

        if sample_count is not None:
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count <= 0
            ):
                raise CNNModelError(
                    "sample_count must be a positive integer."
                )

        smallest_dimension = min(height, width)

        if smallest_dimension <= 64:
            filters = [16, 32]
        elif smallest_dimension <= 128:
            filters = [16, 32, 64]
        else:
            filters = [32, 64, 128]

        if sample_count is not None and sample_count < 300:
            return filters[:2]

        return filters

    @staticmethod
    def _validate_filters(filters: Any) -> list[int]:

        if not isinstance(filters, (list, tuple)) or not filters:
            raise CNNModelError(
                "filters must be a non-empty list of positive integers."
            )

        validated = []

        for value in filters:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value > 512
            ):
                raise CNNModelError(
                    "Each filter count must be between 1 and 512."
                )

            validated.append(value)

        if len(validated) > 5:
            raise CNNModelError(
                "A maximum of 5 convolution blocks is supported."
            )

        return validated

    @staticmethod
    def _validate_pooling_compatibility(
        image_height: int,
        image_width: int,
        filters: list[int],
    ) -> None:
        """
        Validate spatial dimensions before constructing pooling layers.

        Each MaxPooling2D(pool_size=2) approximately halves both
        spatial dimensions. With valid padding, dimensions must
        remain at least 2 before every pooling operation.
        """

        height = image_height
        width = image_width

        for index, _ in enumerate(filters, start=1):

            if height < 2 or width < 2:
                raise CNNModelError(
                    "Too many pooling blocks for the selected image size. "
                    f"Pooling block {index} cannot process spatial dimensions "
                    f"{height}x{width}. Reduce the number of filters/blocks "
                    "or increase image_size."
                )

            height = height // 2
            width = width // 2

    @staticmethod
    def _validate_dropout(value: Any, name: str) -> float:

        if isinstance(value, bool):
            raise CNNModelError(
                f"{name} must be a number between 0 and 1."
            )

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise CNNModelError(
                f"{name} must be a number between 0 and 1."
            )

        if not 0 <= value < 1:
            raise CNNModelError(
                f"{name} must be between 0 and 1."
            )

        return value

    @staticmethod
    def _build_optimizer(
        optimizer_name: str,
        learning_rate: float,
    ) -> tf.keras.optimizers.Optimizer:

        if not isinstance(optimizer_name, str):
            raise CNNModelError("optimizer must be a string.")

        optimizer_name = optimizer_name.strip().lower()

        optimizers = {
            "adam": tf.keras.optimizers.Adam,
            "rmsprop": tf.keras.optimizers.RMSprop,
            "sgd": tf.keras.optimizers.SGD,
        }

        if optimizer_name not in optimizers:
            raise CNNModelError(
                f"Unsupported optimizer: {optimizer_name}."
            )

        if isinstance(learning_rate, bool):
            raise CNNModelError(
                "learning_rate must be a positive number."
            )

        try:
            learning_rate = float(learning_rate)
        except (TypeError, ValueError):
            raise CNNModelError(
                "learning_rate must be a positive number."
            )

        if not 0 < learning_rate <= 1:
            raise CNNModelError(
                "learning_rate must be greater than 0 and at most 1."
            )

        return optimizers[optimizer_name](
            learning_rate=learning_rate
        )

    @classmethod
    def build_model(
        cls,
        image_size: Any = (128, 128),
        channels: int = 3,
        task_type: str = "multiclass_classification",
        num_classes: Optional[int] = None,
        sample_count: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> tf.keras.Model:
        """Build and compile a CNN image classification model."""

        image_height, image_width = cls._validate_image_size(image_size)

        if (
            isinstance(channels, bool)
            or not isinstance(channels, int)
            or channels not in (1, 3)
        ):
            raise CNNModelError(
                "channels must be 1 (grayscale) or 3 (RGB)."
            )

        task = cls._normalize_task(task_type)

        if task == "binary_classification":

            if (
                isinstance(num_classes, bool)
                or not isinstance(num_classes, int)
                or num_classes != 2
            ):
                raise CNNModelError(
                    "Binary classification requires num_classes=2."
                )

        else:

            if (
                isinstance(num_classes, bool)
                or not isinstance(num_classes, int)
                or num_classes < 3
            ):
                raise CNNModelError(
                    "Multiclass classification requires at least 3 classes."
                )

        if sample_count is not None:
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count <= 0
            ):
                raise CNNModelError(
                    "sample_count must be a positive integer."
                )

        config = {} if config is None else config

        if not isinstance(config, dict):
            raise CNNModelError("config must be a dictionary.")

        filters = config.get(
            "filters",
            cls.get_default_filters(
                (image_height, image_width),
                sample_count,
            ),
        )

        filters = cls._validate_filters(filters)

        # Validate pooling dimensions before creating any Keras layers.
        cls._validate_pooling_compatibility(
            image_height,
            image_width,
            filters,
        )

        kernel_size = config.get("kernel_size", 3)

        if (
            isinstance(kernel_size, bool)
            or not isinstance(kernel_size, int)
            or kernel_size not in (3, 5)
        ):
            raise CNNModelError("kernel_size must be 3 or 5.")

        dense_units = config.get("dense_units", 128)

        if (
            isinstance(dense_units, bool)
            or not isinstance(dense_units, int)
            or not 8 <= dense_units <= 1024
        ):
            raise CNNModelError(
                "dense_units must be between 8 and 1024."
            )

        dropout = cls._validate_dropout(
            config.get("dropout", 0.3),
            "dropout",
        )

        dense_dropout = cls._validate_dropout(
            config.get("dense_dropout", 0.4),
            "dense_dropout",
        )

        batch_normalization = config.get("batch_normalization", True)

        if not isinstance(batch_normalization, bool):
            raise CNNModelError(
                "batch_normalization must be True or False."
            )

        augmentation = config.get("augmentation", True)

        if not isinstance(augmentation, bool):
            raise CNNModelError(
                "augmentation must be True or False."
            )

        l2_value = config.get("l2", 0.0001)

        if isinstance(l2_value, bool):
            raise CNNModelError(
                "l2 must be a non-negative number."
            )

        try:
            l2_value = float(l2_value)
        except (TypeError, ValueError):
            raise CNNModelError(
                "l2 must be a non-negative number."
            )

        if l2_value < 0:
            raise CNNModelError("l2 cannot be negative.")

        optimizer_name = config.get("optimizer", "adam")
        learning_rate = config.get("learning_rate", 0.001)

        optimizer = cls._build_optimizer(
            optimizer_name,
            learning_rate,
        )

        regularizer = (
            tf.keras.regularizers.l2(l2_value)
            if l2_value > 0
            else None
        )

        inputs = tf.keras.Input(
            shape=(image_height, image_width, channels),
            dtype=tf.float32,
            name="image_input",
        )

        x = inputs

        # Augmentation is active only during model training.
        if augmentation:
            x = tf.keras.Sequential(
                [
                    tf.keras.layers.RandomFlip("horizontal"),
                    tf.keras.layers.RandomRotation(0.05),
                    tf.keras.layers.RandomZoom(0.10),
                    tf.keras.layers.RandomContrast(0.10),
                ],
                name="image_augmentation",
            )(x)

        # Preprocessing.py already normalizes image pixels to [0, 1].
        # Do not divide by 255 again.
        x = tf.keras.layers.Rescaling(
            1.0,
            name="image_normalization",
        )(x)

        for index, filter_count in enumerate(filters, start=1):

            x = tf.keras.layers.Conv2D(
                filters=filter_count,
                kernel_size=kernel_size,
                padding="same",
                use_bias=not batch_normalization,
                kernel_regularizer=regularizer,
                name=f"conv_{index}",
            )(x)

            if batch_normalization:
                x = tf.keras.layers.BatchNormalization(
                    name=f"conv_batch_norm_{index}"
                )(x)

            x = tf.keras.layers.Activation(
                "relu",
                name=f"conv_activation_{index}",
            )(x)

            x = tf.keras.layers.MaxPooling2D(
                pool_size=2,
                name=f"max_pool_{index}",
            )(x)

            if dropout > 0:
                x = tf.keras.layers.Dropout(
                    dropout,
                    name=f"conv_dropout_{index}",
                )(x)

        x = tf.keras.layers.GlobalAveragePooling2D(
            name="global_average_pooling"
        )(x)

        x = tf.keras.layers.Dense(
            dense_units,
            activation="relu",
            kernel_regularizer=regularizer,
            name="dense_features",
        )(x)

        if dense_dropout > 0:
            x = tf.keras.layers.Dropout(
                dense_dropout,
                name="dense_dropout",
            )(x)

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

        else:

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

        model = tf.keras.Model(
            inputs=inputs,
            outputs=outputs,
            name=f"universal_cnn_{task}",
        )

        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
        )

        model.cnn_config = {
            "model_type": "CNN",
            "framework": "TensorFlow/Keras",
            "task_type": task,
            "image_size": [image_height, image_width],
            "channels": channels,
            "num_classes": num_classes,
            "sample_count": sample_count,
            "filters": filters,
            "kernel_size": kernel_size,
            "dense_units": dense_units,
            "dropout": dropout,
            "dense_dropout": dense_dropout,
            "batch_normalization": batch_normalization,
            "augmentation": augmentation,
            "l2": l2_value,
            "optimizer": optimizer_name,
            "learning_rate": float(learning_rate),
            "loss": loss,
            "input_pixel_range": [0, 1],
        }

        return model


def build_cnn_model(
    image_size: Any = (128, 128),
    channels: int = 3,
    task_type: str = "multiclass_classification",
    num_classes: Optional[int] = None,
    sample_count: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
) -> tf.keras.Model:
    """Convenience function for building CNN models."""

    return CNNModelBuilder.build_model(
        image_size=image_size,
        channels=channels,
        task_type=task_type,
        num_classes=num_classes,
        sample_count=sample_count,
        config=config,
    )
