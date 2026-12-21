
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    KFold,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor,
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

from ml_engine.preprocessor import build_preprocessor

from ml_engine.target_detector import get_task_detection

from ml_engine.model_evaluator import (
    evaluate_model,
    get_cv_scoring,
)


# =====================================
# AVAILABLE MODELS
# =====================================

def get_models(task):

    if task == "Classification":

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=2000
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=1
            ),

            "Extra Trees": ExtraTreesClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=1
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),
        }

    return {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=1
        ),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),
    }


# =====================================
# MODEL TRAINING
# =====================================

def train_models(
    df,
    target_column,
    task="Auto",
    test_size=0.20,
    encoding="One-Hot Encoding",
    scaling="StandardScaler"
):

    # ---------------------------------
    # INPUT VALIDATION
    # ---------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    if len(df.columns) < 2:
        raise ValueError("Dataset must contain features and a target.")

    if not 0 < test_size < 1:
        raise ValueError(
            "Test size must be between 0 and 1."
        )

    # Remove missing target values
    data = df.dropna(
        subset=[target_column]
    ).copy()

    if len(data) < 10:
        raise ValueError(
            "At least 10 usable rows are required."
        )

    X = data.drop(
        columns=[target_column]
    ).copy()

    y_original = data[target_column].copy()

    if X.empty:
        raise ValueError(
            "No feature columns available."
        )

    # ---------------------------------
    # TASK DETECTION
    # ---------------------------------

    detection = get_task_detection(
        y_original,
        task
    )

    resolved_task = detection["task"]

    label_encoder = None

    # ---------------------------------
    # CLASSIFICATION
    # ---------------------------------

    if resolved_task == "Classification":

        y = y_original.astype(str)

        label_encoder = LabelEncoder()

        y = pd.Series(
            label_encoder.fit_transform(y),
            index=y.index
        )

        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ValueError(
                "Classification requires at least 2 classes."
            )

        if class_counts.min() < 2:
            raise ValueError(
                "Every classification class needs at least 2 samples."
            )

        number_of_classes = len(class_counts)

        test_count = max(
            int(round(len(data) * test_size)),
            number_of_classes
        )

        maximum_test_count = (
            len(data) - number_of_classes
        )

        test_count = min(
            test_count,
            maximum_test_count
        )

        if test_count < number_of_classes:
            raise ValueError(
                "Dataset is too small for a stratified split."
            )

        effective_test_size = (
            test_count / len(data)
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=effective_test_size,
            random_state=42,
            stratify=y
        )

        minimum_train_class_count = int(
            y_train.value_counts().min()
        )

        cv_splits = min(
            5,
            minimum_train_class_count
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

    # ---------------------------------
    # REGRESSION
    # ---------------------------------

    else:

        y = pd.to_numeric(
            y_original,
            errors="coerce"
        )

        valid_rows = y.notna()

        X = X.loc[valid_rows].copy()
        y = y.loc[valid_rows].copy()

        if len(y) < 10:
            raise ValueError(
                "Not enough valid numeric target values for Regression."
            )

        if y.nunique() < 2:
            raise ValueError(
                "Regression target must contain at least 2 unique values."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42
        )

        cv_splits = min(
            5,
            len(X_train)
        )

        if cv_splits < 2:
            raise ValueError(
                "Not enough rows for cross-validation."
            )

        cv = KFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=42
        )

    # ---------------------------------
    # TRAINING CONFIGURATION
    # ---------------------------------

    scoring = get_cv_scoring(
        resolved_task
    )

    models = get_models(
        resolved_task
    )

    comparison_rows = []
    trained_models = {}

    best_model = None
    best_model_name = None
    best_cv_score = float("-inf")
    best_metrics = None
    best_y_pred = None

    # ---------------------------------
    # TRAIN AND COMPARE MODELS
    # ---------------------------------

    for model_name, estimator in models.items():

        try:

            preprocessor = build_preprocessor(
                X_train,
                encoding=encoding,
                scaling=scaling
            )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", estimator)
            ])

            # Cross-validation
            # n_jobs=1 avoids multiprocessing issues on Windows

            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                error_score="raise"
            )

            # Train final model
            pipeline.fit(
                X_train,
                y_train
            )

            # Test predictions
            predictions = pipeline.predict(
                X_test
            )

            # Evaluate model
            metrics = evaluate_model(
                y_test,
                predictions,
                resolved_task
            )

            mean_cv_score = float(
                cv_scores.mean()
            )

            comparison_row = {
                "Model": model_name,
                "CV Score": mean_cv_score,
                "CV Std": float(cv_scores.std()),
            }

            if resolved_task == "Classification":

                comparison_row["Test Score"] = (
                    metrics["accuracy"]
                )

            else:

                comparison_row["Test Score"] = (
                    metrics["r2_score"]
                )

            comparison_rows.append(
                comparison_row
            )

            trained_models[model_name] = pipeline

            # Select best model using CV score

            if mean_cv_score > best_cv_score:

                best_cv_score = mean_cv_score

                best_model = pipeline

                best_model_name = model_name

                best_metrics = metrics

                best_y_pred = predictions

        except Exception as error:

            comparison_rows.append({
                "Model": model_name,
                "CV Score": None,
                "CV Std": None,
                "Test Score": None,
                "Error": str(error)
            })

    # ---------------------------------
    # CHECK TRAINING RESULTS
    # ---------------------------------

    if best_model is None:

        errors = [
            f"{row['Model']}: {row.get('Error', 'Unknown error')}"
            for row in comparison_rows
        ]

        raise RuntimeError(
            "All models failed. " + " | ".join(errors)
        )

    # ---------------------------------
    # MODEL COMPARISON
    # ---------------------------------

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison = comparison.sort_values(
        "CV Score",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    # ---------------------------------
    # RETURN RESULTS
    # ---------------------------------

    return {

        "task": resolved_task,

        "task_confidence": detection["confidence"],

        "task_reason": detection["reason"],

        "task_warning": detection["warning"],

        "comparison": comparison,

        "best_model": best_model,

        "best_model_name": best_model_name,

        "best_metrics": best_metrics,

        "feature_columns": X.columns.tolist(),

        "target_column": target_column,

        "label_encoder": label_encoder,

        "y_test": y_test,

        "y_pred": best_y_pred,

        "trained_models": trained_models,

        "test_size": test_size,

        "encoding": encoding,

        "scaling": scaling,

        "cv_score": best_cv_score,

    }
