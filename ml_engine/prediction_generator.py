
def generate_prediction_code():

    return r'''
import joblib
import pandas as pd

from pathlib import Path


MODEL_PATH = "trained_model.joblib"


# =====================================
# LOAD TRAINED MODEL
# =====================================

def load_trained_model(model_path=MODEL_PATH):

    model_path = Path(model_path)

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    try:

        package = joblib.load(model_path)

    except Exception as error:

        raise ValueError(
            f"Could not load model: {error}"
        ) from error

    required = [
        "pipeline",
        "feature_columns",
        "task"
    ]

    for key in required:

        if key not in package:

            raise ValueError(
                f"Invalid model package: missing {key}"
            )

    if not hasattr(package["pipeline"], "predict"):

        raise ValueError(
            "Invalid prediction pipeline."
        )

    return package


# =====================================
# PREDICT NEW DATA
# =====================================

def predict(
    input_data,
    model_path=MODEL_PATH
):

    # Dictionary support
    if isinstance(input_data, dict):

        input_data = pd.DataFrame(
            [input_data]
        )

    if not isinstance(input_data, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame or dictionary."
        )

    if input_data.empty:

        raise ValueError(
            "Input data is empty."
        )

    package = load_trained_model(
        model_path
    )

    feature_columns = package["feature_columns"]

    # Check missing features
    missing = [
        col
        for col in feature_columns
        if col not in input_data.columns
    ]

    if missing:

        raise ValueError(
            "Missing required features: "
            + ", ".join(missing)
        )

    # Preserve training feature order
    prediction_input = input_data[
        feature_columns
    ].copy()

    # Model prediction
    predictions = package["pipeline"].predict(
        prediction_input
    )

    # Restore original classification labels
    if package["task"] == "Classification":

        encoder = package.get(
            "label_encoder"
        )

        if encoder is not None:

            predictions = encoder.inverse_transform(
                predictions.astype(int)
            )

    # Preserve original input columns
    output = input_data.copy()

    output["Prediction"] = predictions

    return output


# =====================================
# LOAD CSV OR EXCEL
# =====================================

def load_input_file(file_path):

    file_path = Path(file_path)

    if not file_path.exists():

        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".csv":

        return pd.read_csv(file_path)

    elif extension in [".xlsx", ".xls"]:

        return pd.read_excel(file_path)

    else:

        raise ValueError(
            "Supported formats: CSV, XLSX, XLS."
        )


# =====================================
# PREDICT FROM CSV OR EXCEL
# =====================================

def predict_file(
    input_file,
    output_file="prediction_results.csv",
    model_path=MODEL_PATH
):

    data = load_input_file(
        input_file
    )

    results = predict(
        data,
        model_path
    )

    output_path = Path(output_file)

    extension = output_path.suffix.lower()

    if extension == ".csv":

        results.to_csv(
            output_path,
            index=False
        )

    elif extension == ".xlsx":

        results.to_excel(
            output_path,
            index=False
        )

    else:

        raise ValueError(
            "Output format must be CSV or XLSX."
        )

    print(
        f"Predictions saved to: {output_path}"
    )

    return results


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    results = predict_file(
        input_file="new_data.csv",
        output_file="prediction_results.csv"
    )

    print("\nPrediction Results:")

    print(
        results.head()
    )
'''
