# Universal AI Studio - Generated ML Project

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
