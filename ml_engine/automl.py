
import io
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    LabelEncoder
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    KFold
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


# =========================================================
# 1. DATASET LOADING
# =========================================================

def get_excel_sheets(file):
    """Return available Excel sheet names."""

    file.seek(0)

    excel_file = pd.ExcelFile(file)
    sheets = excel_file.sheet_names

    file.seek(0)

    return sheets


def load_dataset(file, sheet_name=None):
    """Load CSV, XLSX or XLS dataset."""

    file_name = file.name.lower()

    file.seek(0)

    if file_name.endswith(".csv"):
        df = pd.read_csv(file)

    elif file_name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file, sheet_name=sheet_name)

    else:
        raise ValueError(
            "Unsupported file format. Upload CSV, XLSX or XLS."
        )

    df.columns = df.columns.astype(str)

    return df


# =========================================================
# 2. DATASET ANALYSIS
# =========================================================

def analyze_dataset(df):

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    missing_table = df.isnull().sum()

    missing_table = missing_table[
        missing_table > 0
    ].sort_values(ascending=False)

    analysis = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicates": int(df.duplicated().sum()),
        "missing_values": int(df.isnull().sum().sum()),
        "memory_usage": round(
            df.memory_usage(deep=True).sum() / 1024,
            2
        ),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_table": missing_table
    }

    return analysis


# =========================================================
# 3. DATA CLEANING
# =========================================================

def clean_dataset(df):

    cleaned = df.copy()

    original_rows = len(cleaned)
    original_columns = len(cleaned.columns)

    # Remove completely empty rows
    cleaned = cleaned.dropna(how="all")

    rows_after_empty_removal = len(cleaned)

    # Remove duplicate rows
    cleaned = cleaned.drop_duplicates()

    duplicates_removed = (
        rows_after_empty_removal - len(cleaned)
    )

    # Remove completely empty columns
    empty_columns = cleaned.columns[
        cleaned.isnull().all()
    ].tolist()

    cleaned = cleaned.drop(columns=empty_columns)

    report = {
        "original_rows": original_rows,
        "final_rows": len(cleaned),
        "empty_rows_removed": (
            original_rows - rows_after_empty_removal
        ),
        "duplicates_removed": duplicates_removed,
        "original_columns": original_columns,
        "final_columns": len(cleaned.columns),
        "empty_columns_removed": empty_columns
    }

    return cleaned.reset_index(drop=True), report


# =========================================================
# 4. AUTOMATIC TASK DETECTION
# =========================================================

def detect_task(target_series):

    target = target_series.dropna()

    if target.empty:
        raise ValueError("Target column has no valid values.")

    if (
        target.dtype == "object"
        or target.dtype.name == "category"
        or target.dtype == "bool"
    ):
        return "Classification"

    unique_values = target.nunique()

    if unique_values <= 15:
        return "Classification"

    return "Regression"


# =========================================================
# 5. PREPROCESSING INFORMATION
# =========================================================

def get_preprocessing_info(
    df,
    target_column,
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
):

    feature_columns = [
        col for col in df.columns
        if col != target_column
    ]

    numeric_columns = df[
        feature_columns
    ].select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df[
        feature_columns
    ].select_dtypes(
        exclude=np.number
    ).columns.tolist()

    return {
        "target_column": target_column,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "encoding": encoding,
        "scaling": scaling,
        "numeric_count": len(numeric_columns),
        "categorical_count": len(categorical_columns)
    }


# =========================================================
# 6. DATASET PREPROCESSING FOR DOWNLOAD
# =========================================================

def preprocess_dataset(
    df,
    target_column,
    task="Auto",
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
):
    """
    Prepare an ML-ready dataset for download.

    Important:
    This function is for creating a downloadable
    preprocessed dataset. Model training uses its own
    train-only preprocessing pipeline to avoid leakage.
    """

    if target_column not in df.columns:
        raise ValueError("Selected target column not found.")

    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    processed = df.copy()

    # Remove rows where target is missing
    processed = processed.dropna(
        subset=[target_column]
    ).reset_index(drop=True)

    if processed.empty:
        raise ValueError(
            "No rows remain after removing missing target values."
        )

    # Detect task
    if task == "Auto":
        task = detect_task(processed[target_column])

    if task not in ["Classification", "Regression"]:
        raise ValueError("Invalid ML task selected.")

    X = processed.drop(
        columns=[target_column]
    )

    y = processed[target_column].copy()

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    # Detect column types
    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    # Numeric preprocessing
    if numeric_columns:

        numeric_steps = [
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True
            ))
        ]

        if scaling == "StandardScaler":
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        elif scaling == "MinMaxScaler":
            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

        elif scaling == "No Scaling":
            pass

        else:
            raise ValueError("Invalid scaling method.")

        numeric_pipeline = Pipeline(numeric_steps)

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    # Categorical preprocessing
    if categorical_columns:

        if encoding == "One-Hot Encoding":

            categorical_encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

        elif encoding == "Ordinal Encoding":

            categorical_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )

        else:
            raise ValueError("Invalid encoding method.")

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True
                )
            ),
            ("encoder", categorical_encoder)
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )

    transformed_features = preprocessor.fit_transform(X)

    # Get generated feature names
    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_features,
        columns=feature_names
    )

    # Keep output values numeric
    transformed_df = transformed_df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Handle target separately
    target_mapping = None
    target_encoder = None

    if task == "Classification":

        target_encoder = LabelEncoder()

        encoded_target = target_encoder.fit_transform(
            y.astype(str)
        )

        transformed_df[target_column] = encoded_target

        target_mapping = {
            str(label): int(index)
            for index, label in enumerate(
                target_encoder.classes_
            )
        }

    else:

        numeric_target = pd.to_numeric(
            y,
            errors="coerce"
        )

        valid_mask = numeric_target.notna()

        transformed_df = transformed_df.loc[
            valid_mask
        ].reset_index(drop=True)

        transformed_df[target_column] = (
            numeric_target.loc[valid_mask]
            .reset_index(drop=True)
        )

    info = {
        "task": task,
        "target_column": target_column,
        "encoding": encoding,
        "scaling": scaling,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "original_feature_count": len(X.columns),
        "processed_feature_count": len(feature_names),
        "target_mapping": target_mapping,
        "removed_missing_target_rows": (
            len(df) - len(processed)
        )
    }

    return transformed_df, info


# =========================================================
# 7. TRAINING PREPROCESSOR
# =========================================================

def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# =========================================================
# 8. AVAILABLE ML MODELS
# =========================================================

def get_models(task):

    if task == "Classification":

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=2000
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                random_state=42
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=150,
                random_state=42
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            )
        }

    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=42
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            random_state=42
        ),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        )
    }


# =========================================================
# 9. MODEL TRAINING AND COMPARISON
# =========================================================

def train_models(
    df,
    target_column,
    task="Auto",
    test_size=0.20
):

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    data = df.dropna(
        subset=[target_column]
    ).copy()

    if len(data) < 10:
        raise ValueError(
            "Dataset is too small. At least 10 valid rows are required."
        )

    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    if task == "Auto":
        task = detect_task(y)

    if task not in ["Classification", "Regression"]:
        raise ValueError("Invalid task selected.")

    label_encoder = None

    if task == "Classification":

        label_encoder = LabelEncoder()

        y = label_encoder.fit_transform(
            y.astype(str)
        )

        class_counts = pd.Series(y).value_counts()

        if len(class_counts) < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if class_counts.min() < 2:
            raise ValueError(
                "Each classification class needs at least two samples."
            )

    # Split dataset before fitting preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if task == "Classification" else None
    )

    # Cross-validation configuration
    if task == "Classification":

        minimum_class_count = pd.Series(
            y_train
        ).value_counts().min()

        cv_splits = min(
            5,
            int(minimum_class_count)
        )

        if cv_splits < 2:
            raise ValueError(
                "Not enough training samples per class for cross-validation."
            )

        cv = StratifiedKFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=42
        )

        scoring = "accuracy"

    else:

        cv_splits = min(5, len(X_train))

        if cv_splits < 2:
            raise ValueError(
                "Not enough training samples for cross-validation."
            )

        cv = KFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=42
        )

        scoring = "r2"

    models = get_models(task)

    results = []
    trained_models = {}

    best_score = -np.inf
    best_model = None
    best_model_name = None
    best_metrics = None
    best_predictions = None

    for model_name, estimator in models.items():

        try:

            pipeline = Pipeline([
                ("preprocessor", build_preprocessor(X_train)),
                ("model", estimator)
            ])

            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                error_score="raise"
            )

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            if task == "Classification":

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                precision = precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                metrics = {
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1
                }

                result_row = {
                    "Model": model_name,
                    "CV Accuracy": np.mean(cv_scores),
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1 Score": f1
                }

                current_score = np.mean(cv_scores)

            else:

                r2 = r2_score(
                    y_test,
                    predictions
                )

                mae = mean_absolute_error(
                    y_test,
                    predictions
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                )

                metrics = {
                    "r2_score": r2,
                    "mae": mae,
                    "rmse": rmse
                }

                result_row = {
                    "Model": model_name,
                    "CV R2 Score": np.mean(cv_scores),
                    "R2 Score": r2,
                    "MAE": mae,
                    "RMSE": rmse
                }

                current_score = np.mean(cv_scores)

            results.append(result_row)

            trained_models[model_name] = pipeline

            if current_score > best_score:

                best_score = current_score
                best_model = pipeline
                best_model_name = model_name
                best_metrics = metrics
                best_predictions = predictions

        except Exception as error:

            print(
                f"Model {model_name} failed: {error}"
            )

    if best_model is None:
        raise ValueError(
            "All models failed. Check dataset size, target and feature values."
        )

    comparison = pd.DataFrame(results)

    if task == "Classification":
        comparison = comparison.sort_values(
            by="CV Accuracy",
            ascending=False
        )
    else:
        comparison = comparison.sort_values(
            by="CV R2 Score",
            ascending=False
        )

    return {
        "task": task,
        "comparison": comparison,
        "best_model": best_model,
        "best_model_name": best_model_name,
        "best_metrics": best_metrics,
        "feature_columns": X.columns.tolist(),
        "target_column": target_column,
        "label_encoder": label_encoder,
        "y_test": y_test,
        "y_pred": best_predictions,
        "trained_models": trained_models
    }


# =========================================================
# 10. MODEL EXPORT
# =========================================================

def export_model(training_result):

    model_package = {
        "pipeline": training_result["best_model"],
        "model_name": training_result["best_model_name"],
        "task": training_result["task"],
        "target_column": training_result["target_column"],
        "feature_columns": training_result["feature_columns"],
        "label_encoder": training_result["label_encoder"],
        "metrics": training_result["best_metrics"]
    }

    buffer = io.BytesIO()

    joblib.dump(
        model_package,
        buffer
    )

    buffer.seek(0)

    return buffer
