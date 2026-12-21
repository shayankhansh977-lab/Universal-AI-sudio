
import io
import json
import zipfile

import numpy as np
import pandas as pd

from ml_engine.model_trainer import train_models

from ml_engine.model_exporter import export_model

from ml_engine.package_exporter import create_project_zip

from ml_engine.preprocessor import preprocess_dataset


# =====================================
# CREATE TEST DATA
# =====================================

df = pd.DataFrame({

    "age": np.random.randint(18, 60, 100),

    "salary": np.random.randint(20000, 100000, 100),

    "experience": np.random.randint(0, 20, 100),

    "city": np.random.choice(
        ["Karachi", "Lahore", "Islamabad"],
        100
    ),

    "purchased": np.random.choice(
        ["Yes", "No"],
        100
    )

})


# =====================================
# PREPROCESS DATA
# =====================================

cleaned_df = df.copy()

preprocessed_df, preprocessing_info = preprocess_dataset(
    cleaned_df,
    target_column="purchased"
)

print("Preprocessing successful!")


# =====================================
# TRAIN MODEL
# =====================================

training_result = train_models(
    cleaned_df,
    target_column="purchased"
)

print("Model:", training_result["best_model_name"])


# =====================================
# EXPORT MODEL
# =====================================

model_buffer = export_model(
    training_result
)

print("Model exported!")


# =====================================
# MODEL INFORMATION
# =====================================

model_info = {

    "model_name": training_result["best_model_name"],

    "task": training_result["task"],

    "target_column": training_result["target_column"],

    "metrics": training_result["best_metrics"],

    "encoding": training_result["encoding"],

    "scaling": training_result["scaling"],

    "feature_columns": training_result["feature_columns"],

}


# =====================================
# CREATE PROJECT ZIP
# =====================================

zip_buffer = create_project_zip(
    cleaned_df=cleaned_df,
    preprocessed_df=preprocessed_df,
    model_buffer=model_buffer,
    model_info=model_info
)

print("ZIP created successfully!")


# =====================================
# VERIFY ZIP CONTENTS
# =====================================

with zipfile.ZipFile(
    zip_buffer,
    "r"
) as archive:

    files = archive.namelist()

    print("\nZIP CONTENTS:")

    for file in files:
        print(file)

    assert archive.testzip() is None

    assert any(
        name.endswith("trained_model.joblib")
        for name in files
    )

    assert any(
        name.endswith("prediction.py")
        for name in files
    )

    assert any(
        name.endswith("cleaned_dataset.csv")
        for name in files
    )

    assert any(
        name.endswith("preprocessed_dataset.csv")
        for name in files
    )

    assert any(
        name.endswith("model_info.json")
        for name in files
    )

    assert any(
        name.endswith("requirements.txt")
        for name in files
    )

    assert any(
        name.endswith("README.md")
        for name in files
    )

    metadata_file = next(
        name for name in files
        if name.endswith("model_info.json")
    )

    metadata = json.loads(
        archive.read(metadata_file)
    )

    print("\nModel metadata:", metadata["model_name"])


print("\nPACKAGE EXPORTER TEST SUCCESSFUL!")


from pathlib import Path

# =====================================
# EXTRACT STANDALONE PROJECT
# =====================================

print("\nExtracting standalone ZIP...")

zip_buffer.seek(0)

extract_folder = Path("standalone_test")

extract_folder.mkdir(
    parents=True,
    exist_ok=True
)

with zipfile.ZipFile(zip_buffer, "r") as archive:

    archive.extractall(extract_folder)

project_folder = (
    extract_folder / "Generated_ML_Project"
)

print("ZIP extracted successfully!")


# =====================================
# CREATE NEW TEST DATA
# =====================================

new_data = pd.DataFrame({

    "age": [25, 35, 45],

    "salary": [50000, 70000, 90000],

    "experience": [2, 8, 15],

    "city": [
        "Karachi",
        "Lahore",
        "Islamabad"
    ]

})

new_data.to_csv(
    project_folder / "new_data.csv",
    index=False
)

print("New data CSV created!")

print("\nStandalone project location:")
print(project_folder.resolve())

print("\nREADY FOR STANDALONE TEST!")
