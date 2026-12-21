
import io
import json
import zipfile
import pandas as pd

from datetime import datetime, timezone

from ml_engine.prediction_generator import (
    generate_prediction_code
)


# =====================================
# PROJECT CONFIGURATION
# =====================================

PROJECT_NAME = "Generated_ML_Project"


REQUIREMENTS = """pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
joblib>=1.3.0
openpyxl>=3.1.0
xlrd>=2.0.0
"""


# =====================================
# VALIDATE INPUT DATA
# =====================================

def validate_dataframe(data, name):

    if data is not None and not isinstance(data, pd.DataFrame):

        raise TypeError(
            f"{name} must be a pandas DataFrame or None."
        )


# =====================================
# READ MODEL BUFFER
# =====================================

def read_model_buffer(model_buffer):

    if model_buffer is None:

        raise ValueError(
            "Trained model is required for project export."
        )

    if isinstance(model_buffer, bytes):

        model_bytes = model_buffer

    elif hasattr(model_buffer, "read"):

        if hasattr(model_buffer, "seek"):
            model_buffer.seek(0)

        model_bytes = model_buffer.read()

    else:

        raise TypeError(
            "Model buffer must be bytes or a file-like object."
        )

    if not model_bytes:

        raise ValueError(
            "Model file is empty."
        )

    return model_bytes


# =====================================
# CREATE MODEL INFORMATION
# =====================================

def create_model_info(model_info):

    if model_info is None:
        model_info = {}

    if not isinstance(model_info, dict):

        raise TypeError(
            "Model information must be a dictionary."
        )

    info = model_info.copy()

    info.setdefault(
        "project_name",
        "Universal AI Studio"
    )

    info.setdefault(
        "exported_at",
        datetime.now(timezone.utc).isoformat()
    )

    info.setdefault(
        "package_version",
        "1.0.0"
    )

    return json.dumps(
        info,
        indent=4,
        ensure_ascii=False,
        default=str
    )


# =====================================
# CREATE README
# =====================================

def create_readme():

    return """# Universal AI Studio - Generated ML Project

This package contains your trained Machine Learning model
and the files required to make predictions on new data.

## Project Files

- cleaned_dataset.csv: Cleaned original dataset.
- preprocessed_dataset.csv: Encoded and scaled dataset.
- trained_model.joblib: Complete fitted ML pipeline.
- prediction.py: Ready-to-use prediction functions.
- model_info.json: Model and training metadata.
- requirements.txt: Required Python dependencies.

## 1. Installation

Install Python dependencies:

    pip install -r requirements.txt

## 2. Prepare New Data

Place your new dataset in this folder.

Supported input formats:

- CSV
- XLSX
- XLS

For the default script, name your file:

    new_data.csv

Your input data must contain all original feature columns
used during model training.

Do not include the target column.

## 3. Run Predictions

Run:

    python prediction.py

The output will be saved as:

    prediction_results.csv

## 4. Use the Model in Python

Example:

    import pandas as pd

    from prediction import predict

    data = pd.DataFrame([
        {
            "age": 25,
            "salary": 50000,
            "experience": 2,
            "city": "Karachi"
        }
    ])

    results = predict(data)

    print(results)

## 5. Predict From Excel

Example:

    from prediction import predict_file

    results = predict_file(
        "new_data.xlsx",
        "prediction_results.xlsx"
    )

    print(results)

## Important Notes

- Use original feature values when making predictions.
- Keep feature column names consistent with training data.
- The saved pipeline automatically handles imputation,
  encoding and scaling.
- The preprocessed dataset is provided separately for
  reference and independent use.
- Do not use the preprocessed CSV as input to the saved
  pipeline unless it was specifically trained on those
  transformed columns.

## Model Information

See model_info.json for model details and training metrics.
"""


# =====================================
# CREATE PROJECT ZIP
# =====================================

def create_project_zip(
    cleaned_df,
    preprocessed_df,
    model_buffer,
    model_info,
    prediction_code=None
):

    # Validate datasets
    validate_dataframe(
        cleaned_df,
        "Cleaned dataset"
    )

    validate_dataframe(
        preprocessed_df,
        "Preprocessed dataset"
    )

    # Validate model
    model_bytes = read_model_buffer(
        model_buffer
    )

    # Generate prediction code automatically
    if prediction_code is None:

        prediction_code = generate_prediction_code()

    if not isinstance(prediction_code, str):

        raise TypeError(
            "Prediction code must be a string."
        )

    if not prediction_code.strip():

        raise ValueError(
            "Prediction code cannot be empty."
        )

    # Prepare metadata
    metadata_json = create_model_info(
        model_info
    )

    # Create ZIP in memory
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as archive:

        # ---------------------------------
        # CLEANED DATASET
        # ---------------------------------

        if cleaned_df is not None:

            archive.writestr(
                f"{PROJECT_NAME}/cleaned_dataset.csv",
                cleaned_df.to_csv(index=False)
            )

        # ---------------------------------
        # PREPROCESSED DATASET
        # ---------------------------------

        if preprocessed_df is not None:

            archive.writestr(
                f"{PROJECT_NAME}/preprocessed_dataset.csv",
                preprocessed_df.to_csv(index=False)
            )

        # ---------------------------------
        # TRAINED MODEL
        # ---------------------------------

        archive.writestr(
            f"{PROJECT_NAME}/trained_model.joblib",
            model_bytes
        )

        # ---------------------------------
        # PREDICTION CODE
        # ---------------------------------

        archive.writestr(
            f"{PROJECT_NAME}/prediction.py",
            prediction_code
        )

        # ---------------------------------
        # MODEL INFORMATION
        # ---------------------------------

        archive.writestr(
            f"{PROJECT_NAME}/model_info.json",
            metadata_json
        )

        # ---------------------------------
        # REQUIREMENTS
        # ---------------------------------

        archive.writestr(
            f"{PROJECT_NAME}/requirements.txt",
            REQUIREMENTS
        )

        # ---------------------------------
        # README
        # ---------------------------------

        archive.writestr(
            f"{PROJECT_NAME}/README.md",
            create_readme()
        )

    # Reset buffer
    zip_buffer.seek(0)

    # Verify ZIP integrity
    try:

        with zipfile.ZipFile(
            zip_buffer,
            mode="r"
        ) as archive:

            corrupted_file = archive.testzip()

            if corrupted_file is not None:

                raise ValueError(
                    f"Corrupted ZIP file: {corrupted_file}"
                )

    except zipfile.BadZipFile as error:

        raise ValueError(
            "Generated project ZIP is invalid."
        ) from error

    zip_buffer.seek(0)

    return zip_buffer
