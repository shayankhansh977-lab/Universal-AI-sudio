
import pandas as pd


def analyze_target(target_series):

    if not isinstance(target_series, pd.Series):
        target_series = pd.Series(target_series)

    series = target_series.dropna()

    if series.empty:
        raise ValueError(
            "Target column contains no usable values."
        )

    # Boolean target
    if pd.api.types.is_bool_dtype(series):
        return {
            "task": "Classification",
            "confidence": "High",
            "warning": None,
            "reason": "Boolean target detected."
        }

    # Check whether target is numeric
    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    # Text / categorical target
    if not numeric.notna().all():
        return {
            "task": "Classification",
            "confidence": "High",
            "warning": None,
            "reason": "Categorical or text target detected."
        }

    numeric = numeric.dropna()

    unique_count = numeric.nunique()
    total_count = len(numeric)
    unique_ratio = unique_count / total_count

    if unique_count <= 1:
        raise ValueError(
            "Target column has only one unique value."
        )

    # Binary numeric target
    if unique_count == 2:
        return {
            "task": "Classification",
            "confidence": "High",
            "warning": None,
            "reason": "Binary numeric target detected."
        }

    integer_like = bool(
        ((numeric % 1) == 0).all()
    )

    # Small integer categories with repeated values
    if (
        integer_like
        and unique_count <= 15
        and unique_ratio <= 0.5
        and numeric.min() >= 0
        and numeric.max() <= 15
    ):
        return {
            "task": "Classification",
            "confidence": "Low",
            "warning": (
                "Small integer category values detected. "
                "AutoML selected Classification, but these "
                "values may also represent numerical quantities."
            ),
            "reason": (
                f"{unique_count} unique integer categories detected."
            )
        }

    # Numeric targets with few unique values are ambiguous
    if unique_count <= 15:
        return {
            "task": "Regression",
            "confidence": "Low",
            "warning": (
                "Numeric target has a limited number of unique values. "
                "AutoML selected Regression automatically, but verify "
                "that these values represent a numerical quantity."
            ),
            "reason": (
                f"{unique_count} unique numeric values detected."
            )
        }

    # Continuous numeric target
    return {
        "task": "Regression",
        "confidence": "High",
        "warning": None,
        "reason": "Continuous numeric target detected."
    }


def detect_task(target_series):
    return analyze_target(target_series)["task"]


def resolve_task(target_series, task="Auto"):

    if task == "Auto":
        return detect_task(target_series)

    if task not in [
        "Classification",
        "Regression"
    ]:
        raise ValueError(
            "Task must be Auto, Classification or Regression."
        )

    return task


def get_task_detection(target_series, task="Auto"):

    if task == "Auto":
        return analyze_target(target_series)

    if task not in [
        "Classification",
        "Regression"
    ]:
        raise ValueError(
            "Task must be Auto, Classification or Regression."
        )

    return {
        "task": task,
        "confidence": "Manual",
        "warning": None,
        "reason": "Task manually selected by user."
    }
