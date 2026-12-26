
"""
Universal AI Studio - Deep Learning Preprocessing Engine

Supports:
- Tabular CSV / Excel preprocessing
- Image classification preprocessing
- Automatic string-to-integer image label mapping
- Train / validation / test splitting
- Leakage-safe tabular preprocessing
- CPU/RAM-conscious TensorFlow image pipelines
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


class PreprocessingError(Exception):
    """Raised when preprocessing cannot be completed."""


class DataPreprocessor:

    def __init__(self, random_state: int = 42):
        self.random_state = int(random_state)

    # =====================================================
    # TABULAR CLEANING
    # =====================================================

    def clean_tabular(self, dataframe: pd.DataFrame):

        if not isinstance(dataframe, pd.DataFrame):
            raise PreprocessingError("Input must be a pandas DataFrame.")

        if dataframe.empty:
            raise PreprocessingError("Dataset is empty.")

        df = dataframe.copy(deep=True)

        original_rows = len(df)
        original_columns = len(df.columns)

        for column in df.select_dtypes(
            include=["object", "string"]
        ).columns:

            df[column] = df[column].apply(
                lambda value: (
                    np.nan
                    if isinstance(value, str) and not value.strip()
                    else value.strip()
                    if isinstance(value, str)
                    else value
                )
            )

        empty_columns = [
            column for column in df.columns
            if df[column].isna().all()
        ]

        if empty_columns:
            df = df.drop(columns=empty_columns)

        duplicates_removed = int(df.duplicated().sum())

        if duplicates_removed:
            df = df.drop_duplicates().reset_index(drop=True)

        if df.empty or len(df.columns) == 0:
            raise PreprocessingError(
                "No usable data remains after cleaning."
            )

        report = {
            "original_rows": original_rows,
            "cleaned_rows": len(df),
            "rows_removed": original_rows - len(df),
            "original_columns": original_columns,
            "cleaned_columns": len(df.columns),
            "empty_columns_removed": empty_columns,
            "duplicates_removed": duplicates_removed,
            "missing_values_remaining": int(df.isna().sum().sum()),
            "missing_values_by_column": {
                str(column): int(count)
                for column, count in df.isna().sum().items()
                if count > 0
            },
        }

        return df, report

    # =====================================================
    # TASK DETECTION
    # =====================================================

    @staticmethod
    def detect_task_type(
        target: pd.Series,
        requested_task: str = "auto",
    ) -> str:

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

        threshold = max(20, int(math.ceil(row_count * 0.05)))

        return (
            "classification"
            if unique_count <= threshold
            else "regression"
        )

    # =====================================================
    # TABULAR SPLITTING
    # =====================================================

    def _split_indices(
        self,
        y,
        task_type,
        test_size,
        validation_size,
    ):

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
                "At least 6 usable rows are required."
            )

        warnings = []
        stratify = None

        if task_type == "classification":
            counts = y.value_counts(dropna=False)

            if len(counts) > 1 and counts.min() >= 2:
                stratify = y
            else:
                warnings.append(
                    "Stratification disabled due to small class counts."
                )

        try:
            train_val, test = train_test_split(
                indices,
                test_size=test_size,
                random_state=self.random_state,
                stratify=stratify,
            )
        except ValueError:
            warnings.append(
                "Stratified test split failed; regular split used."
            )

            train_val, test = train_test_split(
                indices,
                test_size=test_size,
                random_state=self.random_state,
            )

        relative_validation = validation_size / (1.0 - test_size)

        stratify_second = None

        if task_type == "classification":
            train_val_y = y.iloc[train_val]
            counts = train_val_y.value_counts(dropna=False)

            if len(counts) > 1 and counts.min() >= 2:
                stratify_second = train_val_y

        try:
            train, validation = train_test_split(
                train_val,
                test_size=relative_validation,
                random_state=self.random_state,
                stratify=stratify_second,
            )
        except ValueError:
            warnings.append(
                "Stratified validation split failed; regular split used."
            )

            train, validation = train_test_split(
                train_val,
                test_size=relative_validation,
                random_state=self.random_state,
            )

        if len(train) == 0 or len(validation) == 0 or len(test) == 0:
            raise PreprocessingError(
                "Dataset is too small for the requested splits."
            )

        return (
            np.asarray(train),
            np.asarray(validation),
            np.asarray(test),
            warnings,
        )

    # =====================================================
    # TABULAR PREPROCESSING
    # =====================================================

    def prepare_tabular(
        self,
        dataframe,
        target_column,
        task_type="auto",
        test_size=0.20,
        validation_size=0.10,
        scaling=True,
        encoding="onehot",
    ):

        cleaned_df, cleaning_report = self.clean_tabular(dataframe)

        if target_column not in cleaned_df.columns:
            raise PreprocessingError(
                f"Target column '{target_column}' was not found."
            )

        df = cleaned_df.copy()
        original_row_count = len(df)

        df = df.dropna(subset=[target_column]).reset_index(drop=True)

        target_missing_removed = original_row_count - len(df)

        if len(df) < 6:
            raise PreprocessingError(
                "At least 6 rows with valid target values are required."
            )

        selected_task = self.detect_task_type(
            df[target_column],
            requested_task=task_type,
        )

        invalid_target_count = 0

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
                    "Not enough valid numeric target values."
                )

        feature_columns = [
            column for column in df.columns
            if column != target_column
        ]

        if not feature_columns:
            raise PreprocessingError(
                "No feature columns remain after separating target."
            )

        X = df[feature_columns].copy()
        y = df[target_column].copy()

        empty_features = [
            column for column in X.columns
            if X[column].isna().all()
        ]

        if empty_features:
            X = X.drop(columns=empty_features)

        if X.shape[1] == 0:
            raise PreprocessingError("All feature columns are empty.")

        feature_columns = list(X.columns)

        numeric_columns = list(
            X.select_dtypes(include=[np.number]).columns
        )

        categorical_columns = [
            column for column in feature_columns
            if column not in numeric_columns
        ]

        encoding = str(encoding).lower().strip()

        if encoding != "onehot":
            raise PreprocessingError(
                "Currently supported encoding option: onehot."
            )

        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if scaling:
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
        except TypeError:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False,
            )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                ("encoder", encoder),
            ]
        )

        transformers = []

        if numeric_columns:
            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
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
            y,
            selected_task,
            test_size,
            validation_size,
        )

        X_train_df = X.iloc[train_indices].copy()
        X_validation_df = X.iloc[validation_indices].copy()
        X_test_df = X.iloc[test_indices].copy()

        y_train_raw = y.iloc[train_indices].copy()
        y_validation_raw = y.iloc[validation_indices].copy()
        y_test_raw = y.iloc[test_indices].copy()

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
            target_encoder.fit(y)

            y_train = target_encoder.transform(y_train_raw)
            y_validation = target_encoder.transform(y_validation_raw)
            y_test = target_encoder.transform(y_test_raw)

            classes = [
                str(value) for value in target_encoder.classes_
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
            "cleaning_report": cleaning_report,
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

    # =====================================================
    # IMAGE RECORD EXTRACTION — FIXED
    # =====================================================

    @staticmethod
    def _extract_image_records(image_data: Any):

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

        if len(set(class_names)) != len(class_names):
            raise PreprocessingError(
                "Duplicate class names were found."
            )

        # IMPORTANT FIX:
        # DatasetLoader provides labels such as "circle",
        # "square", "triangle". Convert these names into IDs.
        label_mapping = {
            class_name: index
            for index, class_name in enumerate(class_names)
        }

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

            # Handle string labels: "circle", "square", etc.
            if isinstance(label, str):

                label_text = label.strip()

                if label_text in label_mapping:
                    label = label_mapping[label_text]

                else:
                    try:
                        label = int(label_text)
                    except ValueError as exc:
                        raise PreprocessingError(
                            f"Unknown image label '{label_text}' "
                            f"at record {index}. Expected one of: "
                            f"{class_names}"
                        ) from exc

            else:
                try:
                    label = int(label)
                except (TypeError, ValueError) as exc:
                    raise PreprocessingError(
                        f"Invalid image label at record {index}."
                    ) from exc

            if label < 0 or label >= len(class_names):
                raise PreprocessingError(
                    f"Image label {label} at record {index} "
                    f"is outside the valid class range."
                )

            paths.append(path)
            labels.append(label)

        if len(set(labels)) < 2:
            raise PreprocessingError(
                "Image classification requires at least 2 classes."
            )

        return paths, labels, class_names

    # =====================================================
    # IMAGE PREPROCESSING
    # =====================================================

    def prepare_image_datasets(
        self,
        image_data: dict,
        image_size=(128, 128),
        batch_size=16,
        test_size=0.15,
        validation_size=0.15,
        augment=False,
        parallel_calls=2,
    ):

        try:
            import tensorflow as tf
        except ImportError as exc:
            raise PreprocessingError(
                "TensorFlow is required for image preprocessing."
            ) from exc

        if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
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
                "Image dimensions cannot exceed 1024 x 1024."
            )

        if not 1 <= batch_size <= 128:
            raise PreprocessingError(
                "batch_size must be between 1 and 128."
            )

        if not 1 <= parallel_calls <= 8:
            raise PreprocessingError(
                "parallel_calls must be between 1 and 8."
            )

        if not 0 < test_size < 1 or not 0 < validation_size < 1:
            raise PreprocessingError(
                "Split sizes must be between 0 and 1."
            )

        if test_size + validation_size >= 0.8:
            raise PreprocessingError(
                "Combined validation and test sizes must be below 80%."
            )

        paths, labels, class_names = self._extract_image_records(
            image_data
        )

        labels_array = np.asarray(labels, dtype=np.int32)
        indices = np.arange(len(paths))

        if len(paths) < 10:
            raise PreprocessingError(
                "At least 10 images are required for image splitting."
            )

        class_counts = np.bincount(
            labels_array,
            minlength=len(class_names),
        )

        warnings = []

        stratify = (
            labels_array
            if len(class_counts) > 1 and class_counts.min() >= 3
            else None
        )

        if stratify is None:
            warnings.append(
                "Image stratification disabled because a class "
                "has fewer than 3 images."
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
                "Stratified image test split failed; regular split used."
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

        validation_counts = np.bincount(
            train_val_labels,
            minlength=len(class_names),
        )

        nonzero_counts = validation_counts[validation_counts > 0]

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
                "Stratified validation split failed; regular split used."
            )

            train_indices, validation_indices = train_test_split(
                train_val_indices,
                test_size=relative_validation_size,
                random_state=self.random_state,
            )

        def select_records(selected_indices):

            selected_paths = [
                paths[int(index)] for index in selected_indices
            ]

            selected_labels = labels_array[selected_indices]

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
                (selected_paths, selected_labels)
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
        )

        test_dataset = create_dataset(
            test_paths,
            test_labels,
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


# =====================================================
# CONVENIENCE FUNCTIONS
# =====================================================

def clean_tabular_dataset(dataframe):
    return DataPreprocessor().clean_tabular(dataframe)


def prepare_tabular_dataset(
    dataframe,
    target_column,
    **kwargs,
):
    return DataPreprocessor().prepare_tabular(
        dataframe=dataframe,
        target_column=target_column,
        **kwargs,
    )


def prepare_image_dataset(image_data, **kwargs):
    return DataPreprocessor().prepare_image_datasets(
        image_data=image_data,
        **kwargs,
    )
