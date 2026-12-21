
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    LabelEncoder,
)
from sklearn.pipeline import Pipeline

from ml_engine.target_detector import (
    get_task_detection,
    resolve_task,
)


def normalize_scaling(scaling):
    if scaling in ("None", "No Scaling"):
        return "None"

    return scaling


def get_preprocessing_info(
    df,
    target_column,
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
):
    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    X = df.drop(columns=[target_column])

    return {
        "target_column": target_column,
        "encoding": encoding,
        "scaling": normalize_scaling(scaling),
        "numeric_columns": X.select_dtypes(
            include="number"
        ).columns.tolist(),
        "categorical_columns": X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist(),
    }


def build_preprocessor(
    X,
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
):
    scaling = normalize_scaling(scaling)

    numeric_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    transformers = []

    # Numeric features
    if numeric_columns:

        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if scaling == "StandardScaler":
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        elif scaling == "MinMaxScaler":
            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

        elif scaling != "None":
            raise ValueError(
                "Unsupported scaling method."
            )

        transformers.append((
            "numeric",
            Pipeline(numeric_steps),
            numeric_columns
        ))

    # Categorical features
    if categorical_columns:

        if encoding == "One-Hot Encoding":
            encoder = OneHotEncoder(
                handle_unknown="ignore"
            )

        elif encoding == "Ordinal Encoding":
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )

        else:
            raise ValueError(
                "Unsupported encoding method."
            )

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            ("encoder", encoder)
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    if not transformers:
        raise ValueError(
            "No usable feature columns found."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def preprocess_dataset(
    df,
    target_column,
    task="Auto",
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
):
    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    data = df.copy()
    original_rows = len(data)

    # Remove missing target rows
    data = data.dropna(
        subset=[target_column]
    ).copy()

    if data.empty:
        raise ValueError(
            "No rows remain after removing missing targets."
        )

    y_original = data[target_column].copy()

    # Centralized task detection
    detection = get_task_detection(
        y_original,
        task
    )

    resolved_task = detection["task"]

    # Regression target conversion
    if resolved_task == "Regression":

        numeric_target = pd.to_numeric(
            y_original,
            errors="coerce"
        )

        valid_rows = numeric_target.notna()

        data = data.loc[valid_rows].copy()
        y_processed = numeric_target.loc[valid_rows]

        if len(data) < 2:
            raise ValueError(
                "Not enough valid numeric target values for Regression."
            )

    else:
        y_processed = y_original.astype(str)

    X = data.drop(
        columns=[target_column]
    ).copy()

    if X.empty:
        raise ValueError(
            "No feature columns available."
        )

    # Identify feature types
    numeric_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    parts = []
    scaling = normalize_scaling(scaling)

    # Numeric features
    if numeric_columns:

        numeric_data = X[numeric_columns].copy()

        for col in numeric_columns:

            numeric_data[col] = pd.to_numeric(
                numeric_data[col],
                errors="coerce"
            )

            median_value = numeric_data[col].median()

            if pd.isna(median_value):
                median_value = 0

            numeric_data[col] = (
                numeric_data[col].fillna(median_value)
            )

        if scaling == "StandardScaler":

            scaler = StandardScaler()

            numeric_data = pd.DataFrame(
                scaler.fit_transform(numeric_data),
                columns=numeric_columns,
                index=numeric_data.index
            )

        elif scaling == "MinMaxScaler":

            scaler = MinMaxScaler()

            numeric_data = pd.DataFrame(
                scaler.fit_transform(numeric_data),
                columns=numeric_columns,
                index=numeric_data.index
            )

        elif scaling != "None":
            raise ValueError(
                "Unsupported scaling method."
            )

        parts.append(
            numeric_data.reset_index(drop=True)
        )

    # Categorical features
    if categorical_columns:

        categorical_data = X[
            categorical_columns
        ].copy()

        for col in categorical_columns:

            mode = categorical_data[col].mode(
                dropna=True
            )

            fill_value = (
                mode.iloc[0]
                if not mode.empty
                else "Unknown"
            )

            categorical_data[col] = (
                categorical_data[col].fillna(fill_value)
            )

        if encoding == "One-Hot Encoding":

            categorical_data = pd.get_dummies(
                categorical_data,
                columns=categorical_columns,
                dtype=int
            )

        elif encoding == "Ordinal Encoding":

            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )

            categorical_data = pd.DataFrame(
                encoder.fit_transform(categorical_data),
                columns=categorical_columns
            )

        else:
            raise ValueError(
                "Unsupported encoding method."
            )

        parts.append(
            categorical_data.reset_index(drop=True)
        )

    if not parts:
        raise ValueError(
            "No usable features found after preprocessing."
        )

    X_processed = pd.concat(
        parts,
        axis=1
    )

    # Encode classification target
    target_encoder = None

    if resolved_task == "Classification":

        target_encoder = LabelEncoder()

        y_processed = target_encoder.fit_transform(
            y_processed.astype(str)
        )

    result = X_processed.reset_index(drop=True)

    result[target_column] = np.asarray(
        y_processed
    )

    target_mapping = None

    if target_encoder is not None:

        target_mapping = dict(
            zip(
                target_encoder.classes_.tolist(),
                range(len(target_encoder.classes_))
            )
        )

    info = {
        "task": resolved_task,
        "target_column": target_column,
        "encoding": encoding,
        "scaling": scaling,
        "original_features": X.columns.tolist(),
        "processed_features": X_processed.columns.tolist(),
        "original_feature_count": len(X.columns),
        "processed_feature_count": len(X_processed.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "removed_missing_target_rows": (
            original_rows - len(data)
        ),
        "target_mapping": target_mapping,
        "detection_confidence": detection["confidence"],
        "detection_reason": detection["reason"],
        "task_warning": detection["warning"],
    }

    return result, info
