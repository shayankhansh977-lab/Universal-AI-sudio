
import numpy as np
import pandas as pd

from ml_engine.model_trainer import train_models

from ml_engine.model_exporter import (
    export_model,
    load_exported_model,
    predict_with_exported_model,
)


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
# TRAIN MODEL
# =====================================

print("\nTraining model...")

result = train_models(
    df,
    target_column="purchased"
)

print("Best model:", result["best_model_name"])


# =====================================
# EXPORT MODEL
# =====================================

print("\nExporting model...")

model_buffer = export_model(result)

print("Model exported successfully!")


# =====================================
# LOAD MODEL
# =====================================

print("\nLoading exported model...")

package = load_exported_model(
    model_buffer
)

print("Model loaded successfully!")

print("Model name:", package["model_name"])


# =====================================
# MAKE PREDICTIONS
# =====================================

new_data = pd.DataFrame({

    "age": [25, 35, 45],

    "salary": [50000, 70000, 90000],

    "experience": [2, 8, 15],

    "city": ["Karachi", "Lahore", "Islamabad"]

})

predictions = predict_with_exported_model(
    package,
    new_data
)

print("\nPredictions:")

print(predictions)

print("\nEXPORTER TEST SUCCESSFUL!")
