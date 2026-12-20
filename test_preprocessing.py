
import pandas as pd

from ml_engine.automl import (
    preprocess_dataset,
    get_preprocessing_info,
    train_models,
    export_model
)

# Sample dataset
df = pd.DataFrame({
    "Age": [20, 25, 30, 35, 40, 45, 22, 28, 33, 38,
            42, 24, 31, 37, 44, 26, 29, 36, 41, 48],
    "Income": [25000, 30000, 45000, 50000, 60000,
               70000, 28000, 35000, 48000, 55000,
               65000, 32000, 46000, 52000, 68000,
               33000, 40000, 58000, 62000, 75000],
    "Gender": ["Male", "Female"] * 10,
    "City": ["Karachi", "Lahore", "Karachi", "Islamabad"] * 5,
    "Purchased": ["No", "Yes"] * 10
})

print("\n1. ORIGINAL DATASET")
print(df.head())

# Preprocessing
processed_df, info = preprocess_dataset(
    df,
    target_column="Purchased",
    task="Classification",
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
)

print("\n2. PREPROCESSED DATASET")
print(processed_df.head())

print("\n3. PREPROCESSING INFORMATION")
print(info)

print("\n4. TARGET ENCODING")
print(info["target_mapping"])

# Training test
training_result = train_models(
    df,
    target_column="Purchased",
    task="Classification",
    test_size=0.20
)

print("\n5. MODEL COMPARISON")
print(training_result["comparison"])

print("\n6. BEST MODEL")
print(training_result["best_model_name"])

# Export test
model_file = export_model(training_result)

print("\n7. MODEL EXPORT")
print("Export successful:", len(model_file.getvalue()) > 0)

print("\nALL TESTS COMPLETED!")
