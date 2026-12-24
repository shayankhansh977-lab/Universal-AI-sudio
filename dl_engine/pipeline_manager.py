
"""
Universal AI Studio - Deep Learning Pipeline Manager

End-to-end TensorFlow/Keras workflow:

Dataset Loading
    -> Dataset Analysis
    -> Data Preprocessing
    -> Automatic Model Selection
    -> Model Building
    -> Training
    -> Evaluation
    -> Prediction
    -> Model Export

Supports:
    - Tabular ANN (CSV / Excel)
    - Image CNN
    - Transfer Learning (MobileNetV2, EfficientNetB0, ResNet50)
    - Binary classification
    - Multiclass classification
    - Regression

Designed with CPU and RAM-conscious defaults.
"""

from __future__ import annotations

import json
import time
import logging

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .dataset_loader import DatasetLoader, DatasetLoaderError
from .preprocessing import DataPreprocessor, PreprocessingError
from .ann_model import ANNModelBuilder, ANNModelError
from .cnn_trainer import CNNModelBuilder, CNNModelError
from .transfer_learning import (
    TransferLearningBuilder,
    TransferLearningError,
)
from .trainer import (
    DeepLearningTrainer,
    TrainingError,
    TrainingResult,
)
from .model_evaluator import (
    ModelEvaluator,
    ModelEvaluationError,
)
from .predictor import (
    DeepLearningPredictor,
    PredictionError,
)
from .model_exporter import (
    ModelExporter,
    ModelExportError,
)


logger = logging.getLogger(__name__)


# =========================================================
# EXCEPTIONS
# =========================================================

class PipelineError(Exception):
    """Raised when the deep learning pipeline fails."""


# =========================================================
# PIPELINE MANAGER
# =========================================================

class DeepLearningPipeline:

    SUPPORTED_MODEL_TYPES = {
        "auto",
        "ann",
        "cnn",
        "transfer_learning",
    }

    SUPPORTED_TRANSFER_ARCHITECTURES = {
        "mobilenetv2",
        "efficientnetb0",
        "resnet50",
    }

    def __init__(
        self,
        workspace_dir: Union[str, Path] = "uploads/dl_datasets",
        export_dir: Union[str, Path] = "dl_model_export",
        random_state: int = 42,
        default_epochs: int = 20,
        default_batch_size: int = 16,
        early_stopping_patience: int = 5,
        threshold: float = 0.5,
        verbose: int = 1,
    ):
        """
        Initialize the complete DL pipeline.

        Args:
            workspace_dir:
                Dataset upload and extraction directory.

            export_dir:
                Default model export directory.

            random_state:
                Reproducible data splitting.

            default_epochs:
                Default training epochs.

            default_batch_size:
                CPU/RAM-conscious batch size.

            early_stopping_patience:
                Early stopping patience.

            threshold:
                Binary classification threshold.

            verbose:
                Keras training verbosity.
        """

        self.workspace_dir = Path(workspace_dir)
        self.export_dir = Path(export_dir)

        self.workspace_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.export_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.random_state = self._positive_integer(
            random_state,
            "random_state",
        )

        self.default_epochs = self._positive_integer(
            default_epochs,
            "default_epochs",
        )

        self.default_batch_size = self._positive_integer(
            default_batch_size,
            "default_batch_size",
        )

        self.early_stopping_patience = self._positive_integer(
            early_stopping_patience,
            "early_stopping_patience",
        )

        self.threshold = self._validate_threshold(threshold)

        if isinstance(verbose, bool) or verbose not in (0, 1, 2):
            raise PipelineError(
                "verbose must be 0, 1, or 2."
            )

        self.verbose = verbose

        # Core components.
        self.loader = DatasetLoader(
            workspace_dir=str(self.workspace_dir),
        )

        self.preprocessor = DataPreprocessor(
            random_state=self.random_state,
        )

        self.trainer = DeepLearningTrainer(
            default_epochs=self.default_epochs,
            default_batch_size=self.default_batch_size,
            early_stopping_patience=self.early_stopping_patience,
            verbose=self.verbose,
        )

        self.evaluator = ModelEvaluator(
            batch_size=self.default_batch_size,
            threshold=self.threshold,
            verbose=0,
        )

        self.exporter = ModelExporter(
            output_dir=str(self.export_dir),
        )

        # Pipeline state.
        self.dataset = None
        self.prepared_data = None
        self.model = None
        self.training_result = None
        self.evaluation_result = None
        self.evaluation_report = None
        self.predictor = None
        self.export_result = None

        self.dataset_type = None
        self.model_type = None
        self.task_type = None

        self.target_column = None
        self.feature_columns = None
        self.class_names = None
        self.image_size = None

        self.training_config = {}

        self.pipeline_started_at = None
        self.pipeline_completed_at = None

    # =====================================================
    # VALIDATION HELPERS
    # =====================================================

    @staticmethod
    def _positive_integer(value: Any, name: str) -> int:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) < 1
        ):
            raise PipelineError(
                f"{name} must be a positive integer."
            )

        return int(value)

    @staticmethod
    def _validate_threshold(value: Any) -> float:

        if isinstance(value, bool) or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            raise PipelineError(
                "threshold must be numeric."
            )

        value = float(value)

        if not np.isfinite(value) or not 0 <= value <= 1:
            raise PipelineError(
                "threshold must be between 0 and 1."
            )

        return value

    @staticmethod
    def _normalize_task(
        task_type: str,
        number_of_classes: Optional[int] = None,
    ) -> str:

        task = str(task_type).strip().lower().replace("-", "_")

        if task in {"regression"}:
            return "regression"

        if task in {
            "classification",
            "binary",
            "binary_classification",
        }:
            if number_of_classes is not None and number_of_classes > 2:
                return "multiclass_classification"

            return "binary_classification"

        if task in {
            "multiclass",
            "multi_class",
            "multiclass_classification",
        }:
            return "multiclass_classification"

        raise PipelineError(
            f"Unsupported task type: {task_type}"
        )

    @staticmethod
    def _normalize_model_type(model_type: str) -> str:

        model_type = (
            str(model_type)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        aliases = {
            "automatic": "auto",
            "auto": "auto",
            "ann": "ann",
            "tabular": "ann",
            "cnn": "cnn",
            "image": "cnn",
            "transfer": "transfer_learning",
            "transfer_learning": "transfer_learning",
        }

        if model_type not in aliases:
            raise PipelineError(
                f"Unsupported model type: {model_type}"
            )

        return aliases[model_type]

    # =====================================================
    # DATASET LOADING
    # =====================================================

    def load_dataset(
        self,
        path: Union[str, Path],
        dataset_type: str = "auto",
    ) -> dict:
        """
        Load CSV, Excel, image folders or supported ZIP datasets.

        Returns the DatasetLoader result.
        """

        try:
            result = self.loader.load_dataset(
                path=path,
                dataset_type=dataset_type,
            )

            self.dataset = result
            self.dataset_type = result["dataset_type"]

            # Reset downstream state.
            self.prepared_data = None
            self.model = None
            self.training_result = None
            self.evaluation_result = None
            self.evaluation_report = None
            self.predictor = None
            self.export_result = None

            self.task_type = None
            self.model_type = None
            self.class_names = None
            self.target_column = None
            self.feature_columns = None

            return result

        except DatasetLoaderError as exc:
            raise PipelineError(
                f"Dataset loading failed: {exc}"
            ) from exc

        except Exception as exc:
            raise PipelineError(
                f"Unexpected dataset loading error: {exc}"
            ) from exc

    # =====================================================
    # DATASET ANALYSIS
    # =====================================================

    def analyze_dataset(self) -> dict:
        """Return the analysis already generated by DatasetLoader."""

        if self.dataset is None:
            raise PipelineError(
                "Load a dataset before analyzing it."
            )

        if self.dataset_type == "tabular":
            return self.dataset.get("analysis", {})

        if self.dataset_type == "image":
            return {
                "dataset_type": "image",
                "total_images": self.dataset.get("total_images"),
                "valid_images": self.dataset.get("valid_images"),
                "invalid_images": self.dataset.get("invalid_images"),
                "class_names": self.dataset.get("class_names"),
                "num_classes": self.dataset.get("num_classes"),
                "class_counts": self.dataset.get("class_counts"),
            }

        raise PipelineError(
            "Unsupported dataset type."
        )

    # =====================================================
    # TABULAR PREPROCESSING
    # =====================================================

    def prepare_tabular_data(
        self,
        target_column: str,
        task_type: str = "auto",
        test_size: float = 0.20,
        validation_size: float = 0.10,
        scaling: bool = True,
        encoding: str = "onehot",
    ) -> dict:
        """
        Clean and prepare tabular data.

        Preprocessor fits transformations on training features only.
        """

        if self.dataset is None:
            raise PipelineError(
                "Load a dataset before preprocessing."
            )

        if self.dataset_type != "tabular":
            raise PipelineError(
                "Tabular preprocessing requires a CSV or Excel dataset."
            )

        if not isinstance(target_column, str) or not target_column.strip():
            raise PipelineError(
                "target_column must be a non-empty string."
            )

        dataframe = self.dataset.get("dataframe")

        if not isinstance(dataframe, pd.DataFrame):
            raise PipelineError(
                "Loaded tabular dataset does not contain a valid DataFrame."
            )

        try:
            result = self.preprocessor.prepare_tabular(
                dataframe=dataframe,
                target_column=target_column,
                task_type=task_type,
                test_size=test_size,
                validation_size=validation_size,
                scaling=scaling,
                encoding=encoding,
            )

            number_of_classes = (
                len(result["classes"])
                if result["classes"] is not None
                else None
            )

            detected_task = result["task_type"]

            if detected_task == "classification":
                normalized_task = self._normalize_task(
                    "classification",
                    number_of_classes,
                )
            else:
                normalized_task = "regression"

            result["model_task_type"] = normalized_task

            self.prepared_data = result
            self.task_type = normalized_task
            self.target_column = target_column
            self.feature_columns = result["feature_columns"]
            self.class_names = result["classes"]
            self.model_type = "tabular"

            # Clear old downstream objects.
            self.model = None
            self.training_result = None
            self.evaluation_result = None
            self.evaluation_report = None
            self.predictor = None
            self.export_result = None

            return result

        except PreprocessingError as exc:
            raise PipelineError(
                f"Tabular preprocessing failed: {exc}"
            ) from exc

        except Exception as exc:
            raise PipelineError(
                f"Unexpected tabular preprocessing error: {exc}"
            ) from exc

    # =====================================================
    # IMAGE PREPROCESSING
    # =====================================================

    def prepare_image_data(
        self,
        image_size: tuple[int, int] = (128, 128),
        batch_size: Optional[int] = None,
        test_size: float = 0.15,
        validation_size: float = 0.15,
        augment: bool = True,
        parallel_calls: int = 2,
    ) -> dict:
        """
        Prepare image classification datasets.

        Converts string class labels from DatasetLoader into integer
        class indices expected by DataPreprocessor.
        """

        if self.dataset is None:
            raise PipelineError(
                "Load an image dataset before preprocessing."
            )

        if self.dataset_type != "image":
            raise PipelineError(
                "Image preprocessing requires an image dataset."
            )

        if (
            not isinstance(image_size, (tuple, list))
            or len(image_size) != 2
        ):
            raise PipelineError(
                "image_size must be a pair, e.g. (128, 128)."
            )

        batch_size = (
            self.default_batch_size
            if batch_size is None
            else self._positive_integer(batch_size, "batch_size")
        )

        class_names = self.dataset.get("class_names", [])

        if not isinstance(class_names, list) or len(class_names) < 2:
            raise PipelineError(
                "Image classification requires at least two classes."
            )

        class_to_index = {
            str(class_name): index
            for index, class_name in enumerate(class_names)
        }

        image_data = dict(self.dataset)
        converted_records = []

        try:
            for record in self.dataset.get("images", []):

                if not isinstance(record, dict):
                    raise PipelineError(
                        "Invalid image record received from DatasetLoader."
                    )

                label = record.get("label")

                if isinstance(label, (int, np.integer)):
                    class_index = int(label)

                else:
                    label = str(label)

                    if label not in class_to_index:
                        raise PipelineError(
                            f"Unknown image class label: {label}"
                        )

                    class_index = class_to_index[label]

                if not 0 <= class_index < len(class_names):
                    raise PipelineError(
                        "Image class index is outside the class range."
                    )

                converted = dict(record)
                converted["label"] = class_index

                converted_records.append(converted)

            if not converted_records:
                raise PipelineError(
                    "No valid image records are available."
                )

            image_data["images"] = converted_records

            result = self.preprocessor.prepare_image_datasets(
                image_data=image_data,
                image_size=tuple(image_size),
                batch_size=batch_size,
                test_size=test_size,
                validation_size=validation_size,
                augment=augment,
                parallel_calls=parallel_calls,
            )

            self.prepared_data = result
            self.image_size = tuple(result["image_size"])
            self.class_names = list(result["class_names"])
            self.task_type = self._normalize_task(
                "classification",
                len(self.class_names),
            )
            self.model_type = "image"

            # Clear old downstream objects.
            self.model = None
            self.training_result = None
            self.evaluation_result = None
            self.evaluation_report = None
            self.predictor = None
            self.export_result = None

            return result

        except PreprocessingError as exc:
            raise PipelineError(
                f"Image preprocessing failed: {exc}"
            ) from exc

        except PipelineError:
            raise

        except Exception as exc:
            raise PipelineError(
                f"Unexpected image preprocessing error: {exc}"
            ) from exc

    # =====================================================
    # MODEL SELECTION
    # =====================================================

    def recommend_model(
        self,
        model_type: str = "auto",
        architecture: str = "mobilenetv2",
    ) -> dict:
        """
        Recommend a model based on the prepared dataset.

        Tabular:
            ANN

        Images:
            CNN by default for CPU-friendly training.
            Transfer learning when explicitly selected.
        """

        if self.prepared_data is None:
            raise PipelineError(
                "Prepare a dataset before selecting a model."
            )

        requested = self._normalize_model_type(model_type)

        if self.dataset_type == "tabular":

            if requested not in {"auto", "ann"}:
                raise PipelineError(
                    "Tabular datasets require an ANN model."
                )

            selected = "ann"

            recommendation = {
                "model_type": selected,
                "display_name": "Artificial Neural Network",
                "reason": (
                    "ANN is selected for structured tabular data."
                ),
                "task_type": self.task_type,
                "input_features": int(
                    self.prepared_data["X_train"].shape[1]
                ),
            }

        elif self.dataset_type == "image":

            if requested == "auto":
                selected = "cnn"
            elif requested in {"cnn", "transfer_learning"}:
                selected = requested
            else:
                raise PipelineError(
                    "Image datasets require CNN or Transfer Learning."
                )

            recommendation = {
                "model_type": selected,
                "display_name": (
                    "Convolutional Neural Network"
                    if selected == "cnn"
                    else "Transfer Learning"
                ),
                "reason": (
                    "CNN is the default CPU-friendly image model."
                    if selected == "cnn"
                    else "Transfer learning reuses pretrained image features."
                ),
                "task_type": self.task_type,
                "image_size": list(self.image_size),
                "number_of_classes": len(self.class_names),
                "architecture": (
                    architecture
                    if selected == "transfer_learning"
                    else None
                ),
            }

        else:
            raise PipelineError(
                "Unsupported dataset type."
            )

        return recommendation

    # =====================================================
    # MODEL BUILDING
    # =====================================================

    def build_model(
        self,
        model_type: str = "auto",
        config: Optional[dict] = None,
        architecture: str = "mobilenetv2",
        weights: Optional[str] = "imagenet",
        freeze_base: bool = True,
        fine_tune: bool = False,
        fine_tune_at: Optional[int] = None,
    ):
        """
        Build an ANN, CNN or Transfer Learning model.

        config contains advanced model settings.
        """

        if self.prepared_data is None:
            raise PipelineError(
                "Prepare the dataset before building a model."
            )

        config = {} if config is None else config

        if not isinstance(config, dict):
            raise PipelineError(
                "config must be a dictionary."
            )

        recommendation = self.recommend_model(
            model_type=model_type,
            architecture=architecture,
        )

        selected_model = recommendation["model_type"]

        try:

            if selected_model == "ann":

                X_train = self.prepared_data["X_train"]

                number_of_classes = (
                    len(self.class_names)
                    if self.class_names is not None
                    else None
                )

                self.model = ANNModelBuilder.build_model(
                    input_dim=int(X_train.shape[1]),
                    task_type=self.task_type,
                    num_classes=number_of_classes,
                    sample_count=int(len(X_train)),
                    config=config,
                )

            elif selected_model == "cnn":

                number_of_classes = len(self.class_names)

                self.model = CNNModelBuilder.build_model(
                    image_size=self.image_size,
                    channels=3,
                    task_type=self.task_type,
                    num_classes=number_of_classes,
                    sample_count=int(
                        self.dataset.get("total_images", 0)
                    ),
                    config=config,
                )

            elif selected_model == "transfer_learning":

                architecture = (
                    str(architecture).strip().lower()
                )

                if architecture not in self.SUPPORTED_TRANSFER_ARCHITECTURES:
                    raise PipelineError(
                        f"Unsupported transfer architecture: {architecture}"
                    )

                self.model = TransferLearningBuilder.build_model(
                    architecture=architecture,
                    image_size=self.image_size,
                    channels=3,
                    task_type=self.task_type,
                    num_classes=len(self.class_names),
                    weights=weights,
                    freeze_base=freeze_base,
                    fine_tune=fine_tune,
                    fine_tune_at=fine_tune_at,
                    config=config,
                )

            else:
                raise PipelineError(
                    f"Unsupported model type: {selected_model}"
                )

            self.model_type = (
                "tabular"
                if selected_model == "ann"
                else "image"
            )

            self.training_config = {
                "selected_model": selected_model,
                "task_type": self.task_type,
                "model_config": dict(config),
                "architecture": (
                    architecture
                    if selected_model == "transfer_learning"
                    else None
                ),
                "weights": (
                    weights
                    if selected_model == "transfer_learning"
                    else None
                ),
                "freeze_base": freeze_base,
                "fine_tune": fine_tune,
                "fine_tune_at": fine_tune_at,
            }

            # Clear old results.
            self.training_result = None
            self.evaluation_result = None
            self.evaluation_report = None
            self.predictor = None
            self.export_result = None

            return self.model

        except (
            ANNModelError,
            CNNModelError,
            TransferLearningError,
        ) as exc:
            raise PipelineError(
                f"Model building failed: {exc}"
            ) from exc

        except PipelineError:
            raise

        except Exception as exc:
            raise PipelineError(
                f"Unexpected model building error: {exc}"
            ) from exc

    # =====================================================
    # TRAINING
    # =====================================================

    def train(
        self,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        early_stopping: bool = True,
        reduce_lr: bool = True,
        save_best_model: bool = True,
        checkpoint_path: Optional[Union[str, Path]] = None,
        callbacks: Optional[list] = None,
        verbose: Optional[int] = None,
    ) -> TrainingResult:
        """
        Train the currently built model.

        Tabular:
            Uses X_train/y_train and validation arrays.

        Image:
            Uses lazy tf.data datasets.
        """

        if self.model is None:
            raise PipelineError(
                "Build a model before training."
            )

        if self.prepared_data is None:
            raise PipelineError(
                "Prepared dataset is not available."
            )

        epochs = (
            self.default_epochs
            if epochs is None
            else self._positive_integer(epochs, "epochs")
        )

        batch_size = (
            self.default_batch_size
            if batch_size is None
            else self._positive_integer(batch_size, "batch_size")
        )

        if checkpoint_path is None:
            checkpoint_path = (
                self.export_dir / "best_model.keras"
            )

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:

            if self.model_type == "tabular":

                train_data = self.prepared_data["X_train"]
                train_labels = self.prepared_data["y_train"]

                validation_data = (
                    self.prepared_data["X_validation"],
                    self.prepared_data["y_validation"],
                )

            elif self.model_type == "image":

                train_data = self.prepared_data["train_dataset"]
                train_labels = None

                validation_data = self.prepared_data[
                    "validation_dataset"
                ]

            else:
                raise PipelineError(
                    "Unknown model type. Build the model again."
                )

            self.training_result = self.trainer.train(
                model=self.model,
                train_data=train_data,
                train_labels=train_labels,
                validation_data=validation_data,
                epochs=epochs,
                batch_size=batch_size,
                early_stopping=early_stopping,
                reduce_lr=reduce_lr,
                save_best_model=save_best_model,
                checkpoint_path=str(checkpoint_path),
                callbacks=callbacks,
                verbose=verbose,
            )

            self.training_config.update({
                "epochs_requested": epochs,
                "batch_size": batch_size,
                "early_stopping": early_stopping,
                "reduce_lr": reduce_lr,
                "save_best_model": save_best_model,
                "checkpoint_path": str(checkpoint_path),
            })

            self.training_config["training_result"] = (
                self.training_result.to_dict()
            )

            # New training invalidates previous evaluation/prediction.
            self.evaluation_result = None
            self.evaluation_report = None
            self.predictor = None
            self.export_result = None

            return self.training_result

        except TrainingError as exc:
            raise PipelineError(
                f"Model training failed: {exc}"
            ) from exc

        except PipelineError:
            raise

        except Exception as exc:
            raise PipelineError(
                f"Unexpected training error: {exc}"
            ) from exc

    # =====================================================
    # IMAGE TEST LABEL EXTRACTION
    # =====================================================

    @staticmethod
    def _get_image_test_labels(test_dataset) -> np.ndarray:
        """
        Extract only test labels from tf.data.Dataset.

        Images are not accumulated into a large NumPy array.
        """

        labels = []

        try:
            for _, batch_labels in test_dataset:
                labels.append(
                    np.asarray(batch_labels.numpy())
                )

        except Exception as exc:
            raise PipelineError(
                f"Could not read image test labels: {exc}"
            ) from exc

        if not labels:
            raise PipelineError(
                "Image test dataset contains no labels."
            )

        return np.concatenate(labels, axis=0)

    # =====================================================
    # MODEL EVALUATION
    # =====================================================

    def evaluate(self) -> dict:
        """
        Evaluate the trained model using the untouched test split.
        """

        if self.model is None:
            raise PipelineError(
                "No model is available for evaluation."
            )

        if self.training_result is None:
            raise PipelineError(
                "Train the model before evaluation."
            )

        if self.prepared_data is None:
            raise PipelineError(
                "Prepared dataset is not available."
            )

        try:

            if self.model_type == "tabular":

                X_test = self.prepared_data["X_test"]
                y_test = self.prepared_data["y_test"]

            elif self.model_type == "image":

                X_test = self.prepared_data["test_dataset"]

                y_test = self._get_image_test_labels(
                    X_test
                )

            else:
                raise PipelineError(
                    "Unknown model type."
                )

            self.evaluation_result = self.evaluator.evaluate(
                model=self.model,
                X_test=X_test,
                y_test=y_test,
                task_type=self.task_type,
                class_names=self.class_names,
            )

            self.evaluation_report = self.evaluator.generate_report(
                self.evaluation_result
            )

            self.export_result = None

            return self.evaluation_result

        except ModelEvaluationError as exc:
            raise PipelineError(
                f"Model evaluation failed: {exc}"
            ) from exc

        except PipelineError:
            raise

        except Exception as exc:
            raise PipelineError(
                f"Unexpected evaluation error: {exc}"
            ) from exc

    # =====================================================
    # PREDICTOR INITIALIZATION
    # =====================================================

    def create_predictor(self) -> DeepLearningPredictor:
        """Create a reusable prediction engine."""

        if self.model is None:
            raise PipelineError(
                "Build a model before creating a predictor."
            )

        if self.prepared_data is None:
            raise PipelineError(
                "Prepared data is not available."
            )

        try:

            if self.model_type == "tabular":

                self.predictor = DeepLearningPredictor(
                    model=self.model,
                    task_type=self.task_type,
                    model_type="tabular",
                    preprocessor=self.prepared_data["preprocessor"],
                    target_encoder=self.prepared_data["target_encoder"],
                    feature_columns=self.feature_columns,
                    class_names=self.class_names,
                    threshold=self.threshold,
                    batch_size=self.default_batch_size,
                )

            else:

                self.predictor = DeepLearningPredictor(
                    model=self.model,
                    task_type=self.task_type,
                    model_type="image",
                    class_names=self.class_names,
                    image_size=self.image_size,
                    threshold=self.threshold,
                    batch_size=self.default_batch_size,
                )

            return self.predictor

        except PredictionError as exc:
            raise PipelineError(
                f"Could not initialize predictor: {exc}"
            ) from exc

        except Exception as exc:
            raise PipelineError(
                f"Unexpected predictor initialization error: {exc}"
            ) from exc

    # =====================================================
    # PREDICTION
    # =====================================================

    def predict(
        self,
        data: Any,
        batch_size: Optional[int] = None,
    ) -> dict:
        """Predict tabular rows or images."""

        if self.predictor is None:
            self.create_predictor()

        try:
            return self.predictor.predict(
                data=data,
                batch_size=batch_size,
            )

        except PredictionError as exc:
            raise PipelineError(
                f"Prediction failed: {exc}"
            ) from exc

    def predict_from_file(
        self,
        file_path: Union[str, Path],
        batch_size: Optional[int] = None,
    ) -> dict:
        """Predict directly from a CSV, Excel or image file."""

        if self.predictor is None:
            self.create_predictor()

        try:
            return self.predictor.predict_from_file(
                file_path=file_path,
                batch_size=batch_size,
            )

        except PredictionError as exc:
            raise PipelineError(
                f"File prediction failed: {exc}"
            ) from exc

    # =====================================================
    # MODEL EXPORT
    # =====================================================

    def export_model(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        model_name: str = "Universal AI Studio DL Model",
        create_zip: bool = True,
        additional_requirements: Optional[list[str]] = None,
    ) -> dict:
        """
        Export model, preprocessing artifacts, metadata,
        prediction script, requirements and ZIP package.
        """

        if self.model is None:
            raise PipelineError(
                "Build a model before exporting."
            )

        if self.training_result is None:
            raise PipelineError(
                "Train the model before exporting."
            )

        if self.evaluation_result is None:
            raise PipelineError(
                "Evaluate the model before exporting."
            )

        destination = (
            self.export_dir
            if output_dir is None
            else Path(output_dir)
        )

        exporter = ModelExporter(
            output_dir=str(destination)
        )

        try:

            if self.model_type == "tabular":

                preprocessor = self.prepared_data["preprocessor"]
                target_encoder = self.prepared_data["target_encoder"]

                image_size = 224

            else:

                preprocessor = None
                target_encoder = None
                image_size = self.image_size

            metadata = {
                "platform": "Universal AI Studio",
                "framework": "TensorFlow/Keras",
                "pipeline_version": "1.0",
                "dataset_type": self.dataset_type,
                "target_column": self.target_column,
                "dataset_report": self.prepared_data.get(
                    "report",
                    {},
                ),
                "model_configuration": self.training_config,
            }

            self.export_result = exporter.export(
                model=self.model,
                task_type=self.task_type,
                model_type=self.model_type,
                preprocessor=preprocessor,
                target_encoder=target_encoder,
                feature_columns=self.feature_columns,
                class_names=self.class_names,
                image_size=image_size,
                threshold=self.threshold,
                training_config=self.training_config,
                evaluation_report=self.evaluation_report,
                model_name=model_name,
                additional_metadata=metadata,
                additional_requirements=additional_requirements,
                create_zip=create_zip,
            )

            return self.export_result

        except ModelExportError as exc:
            raise PipelineError(
                f"Model export failed: {exc}"
            ) from exc

        except Exception as exc:
            raise PipelineError(
                f"Unexpected export error: {exc}"
            ) from exc

    # =====================================================
    # FULL TABULAR WORKFLOW
    # =====================================================

    def run_tabular_pipeline(
        self,
        dataset_path: Union[str, Path],
        target_column: str,
        task_type: str = "auto",
        model_config: Optional[dict] = None,
        preprocessing_config: Optional[dict] = None,
        training_config: Optional[dict] = None,
        export: bool = True,
    ) -> dict:
        """
        Run the complete tabular ANN workflow.

        Returns:
            dataset, preprocessing, model, training,
            evaluation, export and execution information.
        """

        start_time = time.perf_counter()
        self.pipeline_started_at = time.time()

        preprocessing_config = (
            {}
            if preprocessing_config is None
            else dict(preprocessing_config)
        )

        training_config = (
            {}
            if training_config is None
            else dict(training_config)
        )

        try:

            dataset = self.load_dataset(
                dataset_path,
                dataset_type="tabular",
            )

            prepared = self.prepare_tabular_data(
                target_column=target_column,
                task_type=task_type,
                **preprocessing_config,
            )

            model = self.build_model(
                model_type="ann",
                config=model_config,
            )

            training = self.train(
                **training_config
            )

            evaluation = self.evaluate()

            predictor = self.create_predictor()

            exported = (
                self.export_model()
                if export
                else None
            )

            self.pipeline_completed_at = time.time()

            return {
                "success": True,
                "dataset": dataset,
                "preprocessing": prepared,
                "model": model,
                "training": training.to_dict(),
                "evaluation": evaluation,
                "evaluation_report": self.evaluation_report,
                "predictor": predictor,
                "export": exported,
                "execution_time_seconds": round(
                    time.perf_counter() - start_time,
                    4,
                ),
            }

        except Exception as exc:
            raise PipelineError(
                f"Tabular pipeline failed: {exc}"
            ) from exc

    # =====================================================
    # FULL IMAGE WORKFLOW
    # =====================================================

    def run_image_pipeline(
        self,
        dataset_path: Union[str, Path],
        model_type: str = "cnn",
        architecture: str = "mobilenetv2",
        image_size: tuple[int, int] = (128, 128),
        model_config: Optional[dict] = None,
        preprocessing_config: Optional[dict] = None,
        training_config: Optional[dict] = None,
        transfer_config: Optional[dict] = None,
        export: bool = True,
    ) -> dict:
        """
        Run the complete image classification workflow.

        CNN is the default CPU-friendly choice.
        Transfer learning is optional.
        """

        start_time = time.perf_counter()
        self.pipeline_started_at = time.time()

        model_config = (
            {}
            if model_config is None
            else dict(model_config)
        )

        preprocessing_config = (
            {}
            if preprocessing_config is None
            else dict(preprocessing_config)
        )

        training_config = (
            {}
            if training_config is None
            else dict(training_config)
        )

        transfer_config = (
            {}
            if transfer_config is None
            else dict(transfer_config)
        )

        try:

            dataset = self.load_dataset(
                dataset_path,
                dataset_type="image",
            )

            prepared = self.prepare_image_data(
                image_size=image_size,
                **preprocessing_config,
            )

            selected_model = self._normalize_model_type(
                model_type
            )

            if selected_model == "auto":
                selected_model = "cnn"

            if selected_model == "transfer_learning":

                model = self.build_model(
                    model_type="transfer_learning",
                    architecture=architecture,
                    config=model_config,
                    **transfer_config,
                )

            else:

                model = self.build_model(
                    model_type="cnn",
                    config=model_config,
                )

            training = self.train(
                **training_config
            )

            evaluation = self.evaluate()

            predictor = self.create_predictor()

            exported = (
                self.export_model()
                if export
                else None
            )

            self.pipeline_completed_at = time.time()

            return {
                "success": True,
                "dataset": dataset,
                "preprocessing": prepared,
                "model": model,
                "training": training.to_dict(),
                "evaluation": evaluation,
                "evaluation_report": self.evaluation_report,
                "predictor": predictor,
                "export": exported,
                "execution_time_seconds": round(
                    time.perf_counter() - start_time,
                    4,
                ),
            }

        except Exception as exc:
            raise PipelineError(
                f"Image pipeline failed: {exc}"
            ) from exc

    # =====================================================
    # PIPELINE STATUS
    # =====================================================

    def get_status(self) -> dict:
        """Return the current pipeline progress and available objects."""

        return {
            "dataset_loaded": self.dataset is not None,
            "dataset_type": self.dataset_type,
            "dataset_prepared": self.prepared_data is not None,
            "model_built": self.model is not None,
            "model_type": self.model_type,
            "task_type": self.task_type,
            "model_trained": self.training_result is not None,
            "model_evaluated": self.evaluation_result is not None,
            "predictor_ready": self.predictor is not None,
            "model_exported": self.export_result is not None,
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
            "class_names": self.class_names,
            "image_size": self.image_size,
        }

    # =====================================================
    # RESET PIPELINE
    # =====================================================

    def reset(self):
        """Reset pipeline state without deleting uploaded datasets."""

        self.dataset = None
        self.prepared_data = None
        self.model = None
        self.training_result = None
        self.evaluation_result = None
        self.evaluation_report = None
        self.predictor = None
        self.export_result = None

        self.dataset_type = None
        self.model_type = None
        self.task_type = None

        self.target_column = None
        self.feature_columns = None
        self.class_names = None
        self.image_size = None

        self.training_config = {}

        self.pipeline_started_at = None
        self.pipeline_completed_at = None

        return True


# =========================================================
# ALIASES
# =========================================================

PipelineManager = DeepLearningPipeline
DeepLearningPipelineManager = DeepLearningPipeline


# =========================================================
# CONVENIENCE FUNCTIONS
# =========================================================

def run_tabular_pipeline(
    dataset_path: Union[str, Path],
    target_column: str,
    **kwargs,
) -> dict:
    """Convenience function for a complete tabular ANN workflow."""

    pipeline = DeepLearningPipeline()

    return pipeline.run_tabular_pipeline(
        dataset_path=dataset_path,
        target_column=target_column,
        **kwargs,
    )


def run_image_pipeline(
    dataset_path: Union[str, Path],
    **kwargs,
) -> dict:
    """Convenience function for a complete image workflow."""

    pipeline = DeepLearningPipeline()

    return pipeline.run_image_pipeline(
        dataset_path=dataset_path,
        **kwargs,
    )
