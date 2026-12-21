
import io
import joblib
import pandas as pd

from datetime import datetime, timezone


MODEL_VERSION = "1.0.0"


# =====================================
# CREATE MODEL PACKAGE
# =====================================

def create_model_package(training_result):

    required = [
        "best_model",
        "feature_columns",
        "target_column",
        "task",
        "best_model_name",
    ]

    for key in required:

        if key not in training_result:
            raise ValueError(
                f"Training result missing: {key}"
            )

    pipeline = training_result["best_model"]

    if not hasattr(pipeline, "predict"):
        raise ValueError(
            "Invalid model pipeline."
        )

    package = {

        "model_version": MODEL_VERSION,

        "exported_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "pipeline": pipeline,

        "model_name": training_result["best_model_name"],

        "task": training_result["task"],

        "target_column": training_result["target_column"],

        "feature_columns": list(
            training_result["feature_columns"]
        ),

        "label_encoder": training_result.get(
            "label_encoder"
        ),

        "metrics": training_result.get(
            "best_metrics"
        ),

        "encoding": training_result.get(
            "encoding"
        ),

        "scaling": training_result.get(
            "scaling"
        ),

        "task_confidence": training_result.get(
            "task_confidence"
        ),

        "task_reason": training_result.get(
            "task_reason"
        ),

        "task_warning": training_result.get(
            "task_warning"
        ),

        "cv_score": training_result.get(
            "cv_score"
        ),

        "test_size": training_result.get(
            "test_size"
        ),

    }

    return package


# =====================================
# EXPORT MODEL
# =====================================

def export_model(training_result):

    package = create_model_package(
        training_result
    )

    buffer = io.BytesIO()

    joblib.dump(
        package,
        buffer,
        compress=3
    )

    buffer.seek(0)

    return buffer


# =====================================
# LOAD EXPORTED MODEL
# =====================================

def load_exported_model(model_file):

    try:

        if hasattr(model_file, "seek"):
            model_file.seek(0)

        package = joblib.load(
            model_file
        )

        if not isinstance(package, dict):
            raise ValueError(
                "Invalid model package format."
            )

        required = [
            "pipeline",
            "model_name",
            "task",
            "target_column",
            "feature_columns",
        ]

        for key in required:

            if key not in package:
                raise ValueError(
                    f"Model package missing: {key}"
                )

        if not hasattr(
            package["pipeline"],
            "predict"
        ):
            raise ValueError(
                "Loaded pipeline is invalid."
            )

        return package

    except Exception as error:

        raise ValueError(
            f"Could not load exported model: {error}"
        ) from error


# =====================================
# PREDICT USING EXPORTED MODEL
# =====================================

def predict_with_exported_model(
    package,
    input_data
):

    if not isinstance(package, dict):
        raise TypeError(
            "Model package must be a dictionary."
        )

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame."
        )

    pipeline = package["pipeline"]

    feature_columns = package["feature_columns"]

    missing_columns = [
        column
        for column in feature_columns
        if column not in input_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    # Keep the original training feature order
    X = input_data[feature_columns].copy()

    predictions = pipeline.predict(X)

    # Convert encoded classification labels
    # back to their original class names

    label_encoder = package.get("label_encoder")

    if (
        package.get("task") == "Classification"
        and label_encoder is not None
    ):

        predictions = label_encoder.inverse_transform(
            predictions.astype(int)
        )

    return predictions
