
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)


def evaluate_model(y_true, y_pred, task):
    if task == "Classification":
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(
                y_true, y_pred, average="weighted", zero_division=0
            )),
            "recall": float(recall_score(
                y_true, y_pred, average="weighted", zero_division=0
            )),
            "f1_score": float(f1_score(
                y_true, y_pred, average="weighted", zero_division=0
            )),
            "confusion_matrix": confusion_matrix(
                y_true, y_pred
            ).tolist(),
            "classification_report": classification_report(
                y_true, y_pred, output_dict=True, zero_division=0
            ),
        }

    mse = mean_squared_error(y_true, y_pred)

    return {
        "r2_score": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
    }


def get_cv_scoring(task):
    if task == "Classification":
        return "accuracy"

    return "r2"
