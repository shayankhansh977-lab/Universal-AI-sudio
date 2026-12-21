
import pandas as pd

from ml_engine.data_analyzer import analyze_dataset
from ml_engine.data_cleaner import clean_dataset
from ml_engine.target_detector import detect_task, resolve_task
from ml_engine.preprocessor import (
    get_preprocessing_info,
    preprocess_dataset,
    build_preprocessor,
)
from ml_engine.model_trainer import get_models, train_models
from ml_engine.model_evaluator import evaluate_model
from ml_engine.model_exporter import export_model


def get_excel_sheets(file):
    file.seek(0)

    excel_file = pd.ExcelFile(file)
    sheets = excel_file.sheet_names

    file.seek(0)
    return sheets


def load_dataset(file, sheet_name=None):
    filename = getattr(file, "name", "").lower()

    file.seek(0)

    if filename.endswith(".csv"):
        return pd.read_csv(file)

    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(file, sheet_name=sheet_name or 0)

    raise ValueError(
        "Unsupported file format. Upload CSV, XLSX or XLS."
    )


__all__ = [
    "get_excel_sheets",
    "load_dataset",
    "analyze_dataset",
    "clean_dataset",
    "detect_task",
    "resolve_task",
    "get_preprocessing_info",
    "preprocess_dataset",
    "build_preprocessor",
    "get_models",
    "train_models",
    "evaluate_model",
    "export_model",
]
