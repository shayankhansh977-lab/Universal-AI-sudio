
"""
Universal AI Studio - Deep Learning Preprocessing Engine
=======================================================

Supports:
1. Tabular datasets: CSV / Excel
2. Image classification datasets
3. Cleaning and preprocessing as separate stages
4. Train / validation / test splitting
5. Leakage-safe feature preprocessing
6. CPU and RAM-conscious TensorFlow image pipelines

Dependencies:
    pandas
    numpy
    scikit-learn
    tensorflow
    Pillow
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


class PreprocessingError(Exception):
    """Raised when dataset preprocessing cannot be completed."""


class DataPreprocessor:
    """
    Main preprocessing class for Universal AI Studio.

    Tabular workflow:
        clean_tabular()
        prepare_tabular()

    Image workflow:
        prepare_image_datasets()
    """

    def __init__(self, random_state: int = 42):
        self.random_state = int(random_state)

    # =========================================================
    # 1. TABULAR DATA CLEANING
    # =========================================================

    def clean_tabular(
        self,
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Clean a tabular dataset without encoding or scaling it.

        Operations:
        - Make a copy of the original DataFrame.
        - Remove completely empty columns.
        - Convert whitespace-only strings to missing values.
        - Remove duplicate rows.
        - Preserve remaining missing values for preprocessing.

        Returns:
            cleaned_dataframe, cleaning_report
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise PreprocessingError(
                "Input must be a pandas DataFrame."
            )

        if dataframe.empty:
            raise PreprocessingError(
                "Dataset is empty. Upload a dataset containing rows."
            )

        df = dataframe.copy(deep=True)

        original_rows = len(df)
        original_columns = len(df.columns)

        # Convert whitespace-only text into missing values.
        for column in df.select_dtypes(include=["object", "string"]).columns:
            df[column] = df[column].apply(
                lambda value: (
                    np.nan
                    if isinstance(value, str) and not value.strip()
                    else value.strip() if isinstance(value, str) else value
                )
            )

        # Remove columns containing no usable values.
        empty_columns = [
            column
            for column in df.columns
            if df[column].isna().all()
        ]

        if empty_columns:
            df = df.drop(columns=empty_columns)

        # Remove exact duplicate rows.
        duplicates_removed = int(df.duplicated().sum())

        if duplicates_removed:
            df = df.drop_duplicates().reset_index(drop=True)

        if df.empty:
            raise PreprocessingError(
                "No usable rows remain after cleaning."
            )

        if len(df.columns) == 0:
            raise PreprocessingError(
                "No usable columns remain after cleaning."
            )

        missing_values = int(df.isna().sum().sum())

        report = {
            "original_rows": original_rows,
            "cleaned_rows": len(df),
            "rows_removed": original_rows - len(df),
            "original_columns": original_columns,
            "cleaned_columns": len(df.columns),
            "empty_columns_removed": empty_columns,
            "duplicates_removed": duplicates_removed,
            "missing_values_remaining": missing_values,
            "missing_values_by_column": {
                str(column): int(count)
                for column, count in df.isna().sum().items()
                if count > 0
            },
        }

        return df, report

    # =========================================================
    # 2. TASK TYPE DETECTION
    # =========================================================

    @staticmethod
    def detect_task_type(
        target: pd.Series,
        requested_task: str = "auto",
    ) -> str:
        """
        Detect classification or regression.

        Explicit options:
            auto
            classification
            regression
        """

        requested_task = str(requested_task).lower().strip()

        if requested_task in {"classification", "regression"}:
            return requested_task

        if requested_task != "auto":
            raise PreprocessingError(
                "task_type must be auto, classification or regression."
            )

        target = target.dropna()

        if target.empty:
            raise PreprocessingError(
                "Target column contains no usable values."
            )

        if (
            pd.api.types.is_object_dtype(target)
            or pd.api.types.is_string_dtype(target)
            or pd.api.types.is_bool_dtype(target)
            or isinstance(target.dtype, pd.CategoricalDtype)
        ):
            return "classification"

        unique_count = int(target.nunique())
        row_count = len(target)

        classification_threshold = max(
            20,
            int(math.ceil(row_count * 0.05)),
        )

        if unique_count <= classification_threshold:
            return "classification"

        return "regression"

    # =========================================================
    # 3. SAFE DATA SPLITTING
    # =========================================================

    def _split_indices(
        self,
        y: pd.Series,
        task_type: str,
        test_size: float,
        validation_size: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """
        Split row indices into train, validation and test.

        Sizes are fractions of the complete dataset.
        Stratification is attempted for classification.
        """

        if not 0 < test_size < 1:
            raise PreprocessingError(
                "test_size must be between 0 and 1."
            )

        if not 0 < validation_size < 1:
            raise PreprocessingError(
                "validation_size must be between 0 and 1."
            )

        if test_size + validation_size >= 0.8:
            raise PreprocessingError(
                "Combined validation and test sizes must be below 80%."
            )

        indices = np.arange(len(y))

        if len(indices) < 6:
            raise PreprocessingError(
                "At least 6 usable rows are required for "
                "train/validation/test splitting."
            )

        warnings = []

        stratify_first = None

        if task_type == "classification":
            counts = y.value_counts(dropna=False)

            if len(counts) > 1 and counts.min() >= 2:
                stratify_first = y
            else:
                warnings.append(
                    "Stratification was disabled because one or more "
                    "classes have fewer than 2 samples."
                )

        try:
            train_val_indices, test_indices = train_test_split(
                indices,
                test_size=test_size,
                random_state=self.random_state,
                stratify=stratify_first,
            )
        except ValueError:
            warnings.append(
                "Stratified test split was not possible; "
                "using a regular random split."
            )

            train_val_indices, test_indices = train_test_split(
                indices,
                test_size=test_size,
                random_state=self.random_state,
            )

        relative_validation_size = (
            validation_size / (1.0 - test_size)
        )

        stratify_second = None

        if task_type == "classification":
            train_val_y = y.iloc[train_val_indices]
            counts = train_val_y.value_counts(dropna=False)

            if len(counts) > 1 and counts.min() >= 2:
                stratify_second = train_val_y

        try:
            train_indices, validation_indices = train_test_split(
                train_val_indices,
                test_size=relative_validation_size,
                random_state=self.random_state,
                stratify=stratify_second,
            )
        except ValueError:
            warnings.append(
                "Stratified validation split was not possible; "
                "using a regular random split."
            )

            train_indices, validation_indices = train_test_split(
                train_val_indices,
                test_size=relative_validation_size,
                random_state=self.random_state,
            )

        if len(train_indices) == 0 or len(validation_indices) == 0:
            raise PreprocessingError(
                "Dataset is too small for the requested split sizes."
            )

        return (
            np.asarray(train_indices),
            np.asarray(validation_indices),
            np.asarray(test_indices),
            warnings,
        )

    # =========================================================
    # 4. TABULAR PREPROCESSING
    # =========================================================

    def prepare_tabular(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
        task_type: str = "auto",
        test_size: float = 0.20,
        validation_size: float = 0.10,
        scaling: bool = True,
        encoding: str = "onehot",
    ) -> dict:
        """
        Prepare tabular data for ANN training.

        Important:
        - Target is separated from input features.
        - Missing target rows are removed.
        - Numeric/categorical imputers fit on training data only.
        - Encoder and scaler fit on training data only.
        - Original cleaned DataFrame remains readable.

        Returns a dictionary containing:
            X_train, X_validation, X_test
            y_train, y_validation, y_test
            preprocessor
            target_encoder
            feature_names
            classes
            task_type
            cleaned_dataframe
            report
        """

        cleaned_df, cleaning_report = self.clean_tabular(dataframe)

        if target_column not in cleaned_df.columns:
            raise PreprocessingError(
                f"Target column '{target_column}' was not found "
                "in the cleaned dataset."
            )

        # The target must not be used as an input feature.
        df = cleaned_df.copy()

        original_row_count = len(df)

        if df[target_column].isna().any():
            df = df.dropna(subset=[target_column]).reset_index(drop=True)

        if df.empty:
            raise PreprocessingError(
                "No rows remain after removing missing target values."
            )

        target_missing_removed = original_row_count - len(df)

        if len(df) < 6:
            raise PreprocessingError(
                "At least 6 rows with valid target values are required."
            )

        selected_task = self.detect_task_type(
            df[target_column],
            requested_task=task_type,
        )

        # Regression target must be numeric.
        if selected_task == "regression":
            numeric_target = pd.to_numeric(
                df[target_column],
                errors="coerce",
            )

            invalid_target_count = int(numeric_target.isna().sum())

            df[target_column] = numeric_target

            df = df.dropna(subset=[target_column]).reset_index(drop=True)

            if len(df) < 6:
                raise PreprocessingError(
                    "Not enough valid numeric target values "
                    "for regression."
                )
        else:
            invalid_target_count = 0

        feature_columns = [
            column
            for column in df.columns
            if column != target_column
        ]

        if not feature_columns:
            raise PreprocessingError(
                "No feature columns remain after separating the target."
            )

        X = df[feature_columns].copy()
        y = df[target_column].copy()

        # Remove feature columns that are completely empty.
        empty_features = [
            column
            for column in X.columns
            if X[column].isna().all()
        ]

        if empty_features:
            X = X.drop(columns=empty_features)

        if X.shape[1] == 0:
            raise PreprocessingError(
                "All feature columns are empty."
            )

        feature_columns = list(X.columns)

        # Detect numeric and categorical features.
        numeric_columns = list(
            X.select_dtypes(include=[np.number]).columns
        )

        categorical_columns = [
            column
            for column in feature_columns
            if column not in numeric_columns
        ]

        encoding = str(encoding).lower().strip()

        if encoding not in {"onehot"}:
            raise PreprocessingError(
                "Currently supported encoding option: onehot."
            )

        # Numeric pipeline.
        numeric_steps = [
            (
                "imputer",
                SimpleImputer(strategy="median"),
            )
        ]

        if scaling:
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        # Categorical pipeline.
        try:
            one_hot_encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
        except TypeError:
            # Compatibility with older scikit-learn versions.
            one_hot_encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False,
            )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "encoder",
                    one_hot_encoder,
                ),
            ]
        )

        transformers = []

        if numeric_columns:
            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    numeric_columns,
                )
            )

        if categorical_columns:
            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_columns,
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

        (
            train_indices,
            validation_indices,
            test_indices,
            split_warnings,
        ) = self._split_indices(
            y=y,
            task_type=selected_task,
            test_size=test_size,
            validation_size=validation_size,
        )

        X_train_df = X.iloc[train_indices].copy()
        X_validation_df = X.iloc[validation_indices].copy()
        X_test_df = X.iloc[test_indices].copy()

        y_train_raw = y.iloc[train_indices].copy()
        y_validation_raw = y.iloc[validation_indices].copy()
        y_test_raw = y.iloc[test_indices].copy()

        # Fit only on training features.
        try:
            X_train = preprocessor.fit_transform(X_train_df)
            X_validation = preprocessor.transform(X_validation_df)
            X_test = preprocessor.transform(X_test_df)
        except Exception as exc:
            raise PreprocessingError(
                f"Feature preprocessing failed: {exc}"
            ) from exc

        X_train = np.asarray(X_train, dtype=np.float32)
        X_validation = np.asarray(X_validation, dtype=np.float32)
        X_test = np.asarray(X_test, dtype=np.float32)

        target_encoder = None
        classes = None

        if selected_task == "classification":
            target_encoder = LabelEncoder()

            # Label vocabulary only; feature statistics remain
            # fitted exclusively on training data.
            target_encoder.fit(y)

            y_train = target_encoder.transform(y_train_raw)
            y_validation = target_encoder.transform(y_validation_raw)
            y_test = target_encoder.transform(y_test_raw)

            classes = [
                str(value)
                for value in target_encoder.classes_
            ]

            y_train = y_train.astype(np.int32)
            y_validation = y_validation.astype(np.int32)
            y_test = y_test.astype(np.int32)

        else:
            y_train = y_train_raw.to_numpy(dtype=np.float32)
            y_validation = y_validation_raw.to_numpy(dtype=np.float32)
            y_test = y_test_raw.to_numpy(dtype=np.float32)

        try:
            feature_names = list(
                preprocessor.get_feature_names_out()
            )
        except Exception:
            feature_names = [
                f"feature_{index}"
                for index in range(X_train.shape[1])
            ]

        report = {
            "task_type": selected_task,
            "target_column": target_column,
            "original_rows": original_row_count,
            "rows_removed_missing_target": target_missing_removed,
            "invalid_regression_targets": invalid_target_count,
            "feature_columns": feature_columns,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "empty_features_removed": empty_features,
            "input_feature_count": len(feature_columns),
            "processed_feature_count": int(X_train.shape[1]),
            "train_rows": len(train_indices),
            "validation_rows": len(validation_indices),
            "test_rows": len(test_indices),
            "scaling_enabled": bool(scaling),
            "encoding": encoding,
            "classes": classes,
            "warnings": split_warnings,
        }

        return {
            "X_train": X_train,
            "X_validation": X_validation,
            "X_test": X_test,
            "y_train": y_train,
            "y_validation": y_validation,
            "y_test": y_test,
            "preprocessor": preprocessor,
            "target_encoder": target_encoder,
            "feature_names": feature_names,
            "feature_columns": feature_columns,
            "classes": classes,
            "task_type": selected_task,
            "cleaned_dataframe": cleaned_df,
            "prepared_dataframe": df,
            "report": report,
        }

    # =========================================================
    # 5. IMAGE DATASET RECORD EXTRACTION
    # =========================================================

    @staticmethod
    def _extract_image_records(
        image_data: Any,
    ) -> tuple[list[str], list[int], list[str]]:
        """
        Accept image dataset results from DatasetLoader.

        Supported input:
            {
                "images": [{"path": "...", "label": 0}, ...],
                "class_names": ["cat", "dog"]
            }

        Also supports common path/label record key variants.
        """

        if not isinstance(image_data, dict):
            raise PreprocessingError(
                "Image dataset must be provided as a dictionary."
            )

        records = image_data.get("images")

        if records is None:
            records = image_data.get("records")

        if not isinstance(records, (list, tuple)) or not records:
            raise PreprocessingError(
                "No image records were found in the dataset."
            )

        class_names = image_data.get("class_names")

        if class_names is None:
            class_names = image_data.get("classes")

        if not class_names:
            raise PreprocessingError(
                "Image dataset must include class_names."
            )

        class_names = [str(name) for name in class_names]

        paths = []
        labels = []

        for index, record in enumerate(records):
            if isinstance(record, dict):
                path = (
                    record.get("path")
                    or record.get("filepath")
                    or record.get("file_path")
                )

                label = record.get("label")

                if label is None:
                    label = record.get("class_id")

                if label is None:
                    label = record.get("class_index")

            elif isinstance(record, (tuple, list)) and len(record) >= 2:
                path, label = record[0], record[1]

            else:
                raise PreprocessingError(
                    f"Invalid image record at index {index}."
                )

            if path is None or label is None:
                raise PreprocessingError(
                    f"Image record {index} is missing its path or label."
                )

            path = str(Path(path).resolve())

            if not Path(path).is_file():
                raise PreprocessingError(
                    f"Image file does not exist: {path}"
                )

            try:
                label = int(label)
            except (TypeError, ValueError) as exc:
                raise PreprocessingError(
                    f"Invalid image label at record {index}."
                ) from exc

            if label < 0 or label >= len(class_names):
                raise PreprocessingError(
                    f"Image label {label} is outside the class range."
                )

            paths.append(path)
            labels.append(label)

        if len(set(labels)) < 2:
            raise PreprocessingError(
                "Image classification requires at least 2 classes."
            )

        return paths, labels, class_names

    # =========================================================
    # 6. IMAGE DATASET PREPROCESSING
    # =========================================================

    def prepare_image_datasets(
        self,
        image_data: dict,
        image_size: tuple[int, int] = (128, 128),
        batch_size: int = 16,
        test_size: float = 0.15,
        validation_size: float = 0.15,
        augment: bool = False,
        parallel_calls: int = 2,
    ) -> dict:
        """
        Create CPU/RAM-conscious TensorFlow image datasets.

        Features:
        - Train / validation / test split.
        - Aspect-ratio-preserving resize with padding.
        - RGB conversion.
        - Pixel normalization to [0, 1].
        - Optional training-only augmentation.
        - Lazy image loading with tf.data.
        - No full-dataset image caching.

        Returns:
            train_dataset
            validation_dataset
            test_dataset
            class_names
            report
        """

        try:
            import tensorflow as tf
        except ImportError as exc:
            raise PreprocessingError(
                "TensorFlow is required for image preprocessing. "
                "Install it using: python -m pip install tensorflow"
            ) from exc

        if (
            not isinstance(image_size, (tuple, list))
            or len(image_size) != 2
        ):
            raise PreprocessingError(
                "image_size must be a tuple such as (128, 128)."
            )

        height, width = int(image_size[0]), int(image_size[1])

        if height < 16 or width < 16:
            raise PreprocessingError(
                "Image dimensions must be at least 16 x 16."
            )

        if height > 1024 or width > 1024:
            raise PreprocessingError(
                "For CPU/RAM safety, image dimensions cannot exceed "
                "1024 x 1024 in this preprocessing pipeline."
            )

        if batch_size < 1 or batch_size > 128:
            raise PreprocessingError(
                "batch_size must be between 1 and 128."
            )

        if parallel_calls < 1 or parallel_calls > 8:
            raise PreprocessingError(
                "parallel_calls must be between 1 and 8."
            )

        paths, labels, class_names = self._extract_image_records(
            image_data
        )

        labels_array = np.asarray(labels, dtype=np.int32)
        indices = np.arange(len(paths))

        if len(paths) < 10:
            raise PreprocessingError(
                "At least 10 images are recommended for "
                "train/validation/test splitting."
            )

        # Stratified split when each class has enough images.
        class_counts = np.bincount(
            labels_array,
            minlength=len(class_names),
        )

        stratify = (
            labels_array
            if len(class_counts) > 1 and class_counts.min() >= 3
            else None
        )

        warnings = []

        if stratify is None:
            warnings.append(
                "Image stratification was disabled because "
                "one or more classes have fewer than 3 images."
            )

        try:
            train_val_indices, test_indices = train_test_split(
                indices,
                test_size=test_size,
                random_state=self.random_state,
                stratify=stratify,
            )
        except ValueError:
            warnings.append(
                "Stratified image test split failed; "
                "using a regular random split."
            )

            train_val_indices, test_indices = train_test_split(
                indices,
                test_size=test_size,
                random_state=self.random_state,
            )

        relative_validation_size = (
            validation_size / (1.0 - test_size)
        )

        train_val_labels = labels_array[train_val_indices]

        stratify_validation = None

        if len(np.unique(train_val_labels)) > 1:
            validation_counts = np.bincount(
                train_val_labels,
                minlength=len(class_names),
            )

            nonzero_counts = validation_counts[
                validation_counts > 0
            ]

            if (
                len(nonzero_counts) > 1
                and nonzero_counts.min() >= 2
            ):
                stratify_validation = train_val_labels

        try:
            train_indices, validation_indices = train_test_split(
                train_val_indices,
                test_size=relative_validation_size,
                random_state=self.random_state,
                stratify=stratify_validation,
            )
        except ValueError:
            warnings.append(
                "Stratified image validation split failed; "
                "using a regular random split."
            )

            train_indices, validation_indices = train_test_split(
                train_val_indices,
                test_size=relative_validation_size,
                random_state=self.random_state,
            )

        def select_records(selected_indices):
            selected_paths = [
                paths[int(index)]
                for index in selected_indices
            ]

            selected_labels = labels_array[
                selected_indices
            ]

            return selected_paths, selected_labels

        train_paths, train_labels = select_records(train_indices)
        validation_paths, validation_labels = select_records(
            validation_indices
        )
        test_paths, test_labels = select_records(test_indices)

        if not train_paths or not validation_paths or not test_paths:
            raise PreprocessingError(
                "Image dataset is too small for the requested splits."
            )

        # Random augmentation is applied only to training images.
        augmenter = None

        if augment:
            augmenter = tf.keras.Sequential(
                [
                    tf.keras.layers.RandomFlip("horizontal"),
                    tf.keras.layers.RandomRotation(0.05),
                    tf.keras.layers.RandomZoom(0.10),
                ],
                name="training_augmentation",
            )

        def load_and_preprocess(path, label, training=False):
            image_bytes = tf.io.read_file(path)

            image = tf.io.decode_image(
                image_bytes,
                channels=3,
                expand_animations=False,
            )

            image.set_shape([None, None, 3])

            # Preserve aspect ratio and pad to fixed dimensions.
            image = tf.image.resize_with_pad(
                image,
                target_height=height,
                target_width=width,
                method="bilinear",
            )

            image = tf.cast(image, tf.float32) / 255.0

            if training and augmenter is not None:
                image = augmenter(image, training=True)

            image = tf.ensure_shape(
                image,
                [height, width, 3],
            )

            label = tf.cast(label, tf.int32)

            return image, label

        def create_dataset(
            selected_paths,
            selected_labels,
            training=False,
        ):
            dataset = tf.data.Dataset.from_tensor_slices(
                (
                    selected_paths,
                    selected_labels,
                )
            )

            if training:
                dataset = dataset.shuffle(
                    buffer_size=min(len(selected_paths), 512),
                    seed=self.random_state,
                    reshuffle_each_iteration=True,
                )

            dataset = dataset.map(
                lambda path, label: load_and_preprocess(
                    path,
                    label,
                    training=training,
                ),
                num_parallel_calls=parallel_calls,
            )

            dataset = dataset.batch(
                batch_size,
                drop_remainder=False,
            )

            # Small prefetch buffer to avoid excessive RAM use.
            dataset = dataset.prefetch(1)

            return dataset

        train_dataset = create_dataset(
            train_paths,
            train_labels,
            training=True,
        )

        validation_dataset = create_dataset(
            validation_paths,
            validation_labels,
            training=False,
        )

        test_dataset = create_dataset(
            test_paths,
            test_labels,
            training=False,
        )

        report = {
            "dataset_type": "image_classification",
            "total_images": len(paths),
            "class_names": class_names,
            "class_counts": {
                class_names[index]: int(class_counts[index])
                for index in range(len(class_names))
            },
            "train_images": len(train_paths),
            "validation_images": len(validation_paths),
            "test_images": len(test_paths),
            "image_size": (height, width),
            "batch_size": batch_size,
            "augmentation_enabled": bool(augment),
            "aspect_ratio_preserved": True,
            "normalization": "pixel values scaled to [0, 1]",
            "warnings": warnings,
        }

        return {
            "train_dataset": train_dataset,
            "validation_dataset": validation_dataset,
            "test_dataset": test_dataset,
            "class_names": class_names,
            "report": report,
            "image_size": (height, width),
            "num_classes": len(class_names),
        }


# =============================================================
# CONVENIENCE FUNCTIONS
# =============================================================

def clean_tabular_dataset(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Convenience wrapper for tabular cleaning."""

    return DataPreprocessor().clean_tabular(dataframe)


def prepare_tabular_dataset(
    dataframe: pd.DataFrame,
    target_column: str,
    **kwargs,
) -> dict:
    """Convenience wrapper for tabular preprocessing."""

    return DataPreprocessor().prepare_tabular(
        dataframe=dataframe,
        target_column=target_column,
        **kwargs,
    )


def prepare_image_dataset(
    image_data: dict,
    **kwargs,
) -> dict:
    """Convenience wrapper for image preprocessing."""

    return DataPreprocessor().prepare_image_datasets(
        image_data=image_data,
        **kwargs,
    )
