
"""
Universal AI Studio
Deep Learning Engine - Transfer Learning

Supported architectures:
- MobileNetV2
- EfficientNetB0
- ResNet50

Features:
- ImageNet pretrained weights
- Custom classification head
- Binary and multiclass classification
- Feature extraction
- Fine-tuning
- Architecture-specific preprocessing
- Batch normalization stability
- CPU-friendly defaults

Input contract:
Images must be RGB float32 tensors normalized to [0, 1].

Framework: TensorFlow / Keras
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import tensorflow as tf


class TransferLearningError(Exception):
    """Raised when transfer learning configuration is invalid."""


@tf.keras.utils.register_keras_serializable(
    package="UniversalAIStudio"
)
class ApplicationPreprocessing(tf.keras.layers.Layer):
    """Architecture-specific preprocessing for pretrained models."""

    def __init__(self, architecture: str, **kwargs):
        super().__init__(**kwargs)
        self.architecture = architecture

    def call(self, inputs):
        # Input images are normalized to [0, 1].
        x = inputs * 255.0

        if self.architecture == "mobilenetv2":
            return tf.keras.applications.mobilenet_v2.preprocess_input(x)

        if self.architecture == "resnet50":
            return tf.keras.applications.resnet50.preprocess_input(x)

        if self.architecture == "efficientnetb0":
            # EfficientNetB0 contains internal input rescaling.
            return tf.keras.applications.efficientnet.preprocess_input(x)

        raise TransferLearningError(
            f"Unsupported architecture: {self.architecture}"
        )

    def get_config(self):
        config = super().get_config()
        config.update({"architecture": self.architecture})
        return config


class TransferLearningBuilder:
    """Build pretrained image classification models."""

    ARCHITECTURES = {
        "mobilenetv2": tf.keras.applications.MobileNetV2,
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "resnet50": tf.keras.applications.ResNet50,
    }

    @staticmethod
    def _validate_image_size(image_size: Any) -> Tuple[int, int]:

        if isinstance(image_size, int) and not isinstance(image_size, bool):
            height = width = image_size

        elif isinstance(image_size, (tuple, list)) and len(image_size) == 2:
            height, width = image_size

        else:
            raise TransferLearningError(
                "image_size must be an integer or (height, width)."
            )

        for value in (height, width):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 32
                or value > 2048
            ):
                raise TransferLearningError(
                    "Image dimensions must be integers between 32 and 2048."
                )

        return height, width

    @classmethod
    def _normalize_architecture(cls, architecture: str) -> str:

        if not isinstance(architecture, str):
            raise TransferLearningError(
                "architecture must be a string."
            )

        architecture = (
            architecture.strip()
            .lower()
            .replace("-", "")
            .replace("_", "")
            .replace(" ", "")
        )

        aliases = {
            "mobilenet": "mobilenetv2",
            "mobilenetv2": "mobilenetv2",
            "efficientnet": "efficientnetb0",
            "efficientnetb0": "efficientnetb0",
            "resnet": "resnet50",
            "resnet50": "resnet50",
        }

        architecture = aliases.get(architecture, architecture)

        if architecture not in cls.ARCHITECTURES:
            raise TransferLearningError(
                "Supported architectures: MobileNetV2, "
                "EfficientNetB0, ResNet50."
            )

        return architecture

    @staticmethod
    def _normalize_task(task_type: str) -> str:

        if not isinstance(task_type, str):
            raise TransferLearningError(
                "task_type must be a string."
            )

        task = (
            task_type.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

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
            raise TransferLearningError(
                "Transfer learning supports binary or multiclass classification."
            )

        return task

    @staticmethod
    def _validate_dropout(value: Any) -> float:

        if isinstance(value, bool):
            raise TransferLearningError(
                "dropout must be a number between 0 and 1."
            )

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise TransferLearningError(
                "dropout must be a number between 0 and 1."
            )

        if not 0 <= value < 1:
            raise TransferLearningError(
                "dropout must be between 0 and 1."
            )

        return value

    @staticmethod
    def _build_optimizer(
        optimizer_name: str,
        learning_rate: float,
    ) -> tf.keras.optimizers.Optimizer:

        if not isinstance(optimizer_name, str):
            raise TransferLearningError(
                "optimizer must be a string."
            )

        optimizer_name = optimizer_name.strip().lower()

        optimizers = {
            "adam": tf.keras.optimizers.Adam,
            "rmsprop": tf.keras.optimizers.RMSprop,
            "sgd": tf.keras.optimizers.SGD,
        }

        if optimizer_name not in optimizers:
            raise TransferLearningError(
                f"Unsupported optimizer: {optimizer_name}."
            )

        if isinstance(learning_rate, bool):
            raise TransferLearningError(
                "learning_rate must be positive."
            )

        try:
            learning_rate = float(learning_rate)
        except (TypeError, ValueError):
            raise TransferLearningError(
                "learning_rate must be positive."
            )

        if not 0 < learning_rate <= 1:
            raise TransferLearningError(
                "learning_rate must be greater than 0 and at most 1."
            )

        return optimizers[optimizer_name](
            learning_rate=learning_rate
        )

    @classmethod
    def build_model(
        cls,
        architecture: str = "mobilenetv2",
        image_size: Any = (128, 128),
        channels: int = 3,
        task_type: str = "multiclass_classification",
        num_classes: Optional[int] = None,
        weights: Optional[str] = "imagenet",
        freeze_base: bool = True,
        fine_tune: bool = False,
        fine_tune_at: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> tf.keras.Model:
        """Build a transfer learning classification model."""

        architecture = cls._normalize_architecture(architecture)

        image_height, image_width = cls._validate_image_size(image_size)

        if (
            isinstance(channels, bool)
            or not isinstance(channels, int)
            or channels != 3
        ):
            raise TransferLearningError(
                "Pretrained applications require 3-channel RGB images."
            )

        task = cls._normalize_task(task_type)

        if task == "binary_classification":
            if (
                isinstance(num_classes, bool)
                or not isinstance(num_classes, int)
                or num_classes != 2
            ):
                raise TransferLearningError(
                    "Binary classification requires num_classes=2."
                )
        else:
            if (
                isinstance(num_classes, bool)
                or not isinstance(num_classes, int)
                or num_classes < 3
            ):
                raise TransferLearningError(
                    "Multiclass classification requires at least 3 classes."
                )

        if weights not in ("imagenet", None):
            raise TransferLearningError(
                "weights must be 'imagenet' or None."
            )

        if not isinstance(freeze_base, bool):
            raise TransferLearningError(
                "freeze_base must be True or False."
            )

        if not isinstance(fine_tune, bool):
            raise TransferLearningError(
                "fine_tune must be True or False."
            )

        if fine_tune_at is not None:
            if (
                isinstance(fine_tune_at, bool)
                or not isinstance(fine_tune_at, int)
                or fine_tune_at < 0
            ):
                raise TransferLearningError(
                    "fine_tune_at must be a non-negative integer."
                )

        if fine_tune and fine_tune_at is not None and freeze_base:
            raise TransferLearningError(
                "Set freeze_base=False when enabling fine-tuning."
            )

        if not fine_tune and not freeze_base:
            raise TransferLearningError(
                "Set fine_tune=True when freeze_base=False."
            )

        config = {} if config is None else config

        if not isinstance(config, dict):
            raise TransferLearningError(
                "config must be a dictionary."
            )

        dense_units = config.get("dense_units", 128)

        if (
            isinstance(dense_units, bool)
            or not isinstance(dense_units, int)
            or not 8 <= dense_units <= 1024
        ):
            raise TransferLearningError(
                "dense_units must be between 8 and 1024."
            )

        dropout = cls._validate_dropout(config.get("dropout", 0.3))

        optimizer_name = config.get("optimizer", "adam")
        learning_rate = config.get("learning_rate", 0.001)

        optimizer = cls._build_optimizer(
            optimizer_name,
            learning_rate,
        )

        inputs = tf.keras.Input(
            shape=(image_height, image_width, 3),
            dtype=tf.float32,
            name="image_input",
        )

        x = ApplicationPreprocessing(
            architecture=architecture,
            name="application_preprocessing",
        )(inputs)

        application_class = cls.ARCHITECTURES[architecture]

        try:
            base_model = application_class(
                include_top=False,
                weights=weights,
                input_shape=(image_height, image_width, 3),
            )
        except Exception as exc:
            raise TransferLearningError(
                f"Could not initialize {architecture}. "
                f"Check internet access if ImageNet weights are requested. "
                f"Details: {exc}"
            ) from exc

        if fine_tune:

            base_model.trainable = True

            if fine_tune_at is None:
                fine_tune_at = int(len(base_model.layers) * 0.8)

            if fine_tune_at >= len(base_model.layers):
                raise TransferLearningError(
                    "fine_tune_at must be smaller than the number "
                    "of pretrained model layers."
                )

            for index, layer in enumerate(base_model.layers):

                layer.trainable = index >= fine_tune_at

                if isinstance(
                    layer,
                    tf.keras.layers.BatchNormalization
                ):
                    layer.trainable = False

        else:
            base_model.trainable = False

        x = base_model(x, training=False)

        x = tf.keras.layers.GlobalAveragePooling2D(
            name="global_average_pooling"
        )(x)

        x = tf.keras.layers.Dense(
            dense_units,
            activation="relu",
            name="classification_features",
        )(x)

        if dropout > 0:
            x = tf.keras.layers.Dropout(
                dropout,
                name="classification_dropout",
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
            name=f"universal_{architecture}_{task}",
        )

        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
        )

        model.transfer_config = {
            "model_type": "Transfer Learning",
            "framework": "TensorFlow/Keras",
            "architecture": architecture,
            "weights": weights,
            "task_type": task,
            "image_size": [image_height, image_width],
            "channels": 3,
            "num_classes": num_classes,
            "freeze_base": freeze_base,
            "fine_tune": fine_tune,
            "fine_tune_at": fine_tune_at if fine_tune else None,
            "base_model_layers": len(base_model.layers),
            "trainable_base_layers": sum(
                1 for layer in base_model.layers if layer.trainable
            ),
            "dense_units": dense_units,
            "dropout": dropout,
            "optimizer": optimizer_name,
            "learning_rate": float(learning_rate),
            "loss": loss,
            "input_pixel_range": [0, 1],
            "preprocessing": architecture,
        }

        return model


def build_transfer_model(
    architecture: str = "mobilenetv2",
    image_size: Any = (128, 128),
    channels: int = 3,
    task_type: str = "multiclass_classification",
    num_classes: Optional[int] = None,
    weights: Optional[str] = "imagenet",
    freeze_base: bool = True,
    fine_tune: bool = False,
    fine_tune_at: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
) -> tf.keras.Model:
    """Convenience function for building transfer learning models."""

    return TransferLearningBuilder.build_model(
        architecture=architecture,
        image_size=image_size,
        channels=channels,
        task_type=task_type,
        num_classes=num_classes,
        weights=weights,
        freeze_base=freeze_base,
        fine_tune=fine_tune,
        fine_tune_at=fine_tune_at,
        config=config,
    )
