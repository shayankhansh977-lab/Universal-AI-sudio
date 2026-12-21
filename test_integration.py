
import pandas as pd
import numpy as np

from ml_engine.preprocessor import preprocess_dataset
from ml_engine.model_trainer import train_models


# =====================================
# CLASSIFICATION TEST
# =====================================

print("\n========== CLASSIFICATION TEST ==========")

classification_df = pd.DataFrame({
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

try:
    processed_df, info = preprocess_dataset(
        classification_df,
        target_column="purchased"
    )

    print("Preprocessing:", info["task"])
    print("Processed shape:", processed_df.shape)

    result = train_models(
        classification_df,
        target_column="purchased"
    )

    print("Detected task:", result["task"])
    print("Best model:", result["best_model_name"])
    print("Metrics:", result["best_metrics"])

except Exception as e:
    print("Classification Error:", str(e))


# =====================================
# REGRESSION TEST
# =====================================

print("\n========== REGRESSION TEST ==========")

regression_df = pd.DataFrame({
    "area": np.random.randint(500, 5000, 100),
    "bedrooms": np.random.randint(1, 6, 100),
    "age": np.random.randint(1, 30, 100),
    "city": np.random.choice(
        ["Karachi", "Lahore", "Islamabad"],
        100
    ),
    "price": np.random.randint(1000000, 20000000, 100)
})

try:
    processed_df, info = preprocess_dataset(
        regression_df,
        target_column="price"
    )

    print("Preprocessing:", info["task"])
    print("Processed shape:", processed_df.shape)

    result = train_models(
        regression_df,
        target_column="price"
    )

    print("Detected task:", result["task"])
    print("Best model:", result["best_model_name"])
    print("Metrics:", result["best_metrics"])

except Exception as e:
    print("Regression Error:", str(e))
