
from pathlib import Path
import json
import numpy as np


class CVModelEvaluator:
    """
    Computer Vision model evaluation engine.

    Supports:
    - Image classification metrics
    - Object detection metrics using Ultralytics validation
    - Confusion matrix
    - Per-class metrics
    - JSON report export
    """

    def __init__(self, output_dir="outputs/cv_evaluation"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results = {}
        self.status = "idle"

    @staticmethod
    def _validate_task(task):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A valid evaluation task is required.")

        task = task.strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "classification": "image_classification",
            "image_classification": "image_classification",
            "detection": "object_detection",
            "object_detection": "object_detection",
        }

        if task not in aliases:
            raise ValueError(
                "Supported tasks: image_classification and object_detection."
            )

        return aliases[task]

    @staticmethod
    def _validate_labels_and_predictions(y_true, y_pred):
        if y_true is None or y_pred is None:
            raise ValueError("Labels and predictions are required.")

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if y_true.size == 0 or y_pred.size == 0:
            raise ValueError("Labels and predictions cannot be empty.")

        if y_true.ndim != 1 or y_pred.ndim != 1:
            raise ValueError(
                "Classification labels and predictions must be one-dimensional."
            )

        if len(y_true) != len(y_pred):
            raise ValueError(
                "Labels and predictions must have equal lengths."
            )

        if not np.issubdtype(y_true.dtype, np.integer):
            raise ValueError("True labels must contain integer class IDs.")

        if not np.issubdtype(y_pred.dtype, np.integer):
            raise ValueError(
                "Predicted labels must contain integer class IDs."
            )

        if np.any(y_true < 0) or np.any(y_pred < 0):
            raise ValueError("Class IDs cannot be negative.")

        return y_true.astype(int), y_pred.astype(int)

    @staticmethod
    def _validate_class_names(class_names, y_true, y_pred):
        if class_names is None:
            maximum = int(max(np.max(y_true), np.max(y_pred)))
            return [str(index) for index in range(maximum + 1)]

        if not isinstance(class_names, (list, tuple)) or not class_names:
            raise ValueError("Class names must be a non-empty list.")

        if any(not isinstance(name, str) or not name.strip() for name in class_names):
            raise ValueError("Every class name must be a non-empty string.")

        maximum = int(max(np.max(y_true), np.max(y_pred)))

        if maximum >= len(class_names):
            raise ValueError(
                "Class names do not cover all class IDs."
            )

        return list(class_names)

    def evaluate_classification(
        self,
        y_true,
        y_pred,
        class_names=None,
        save_report=True,
    ):
        y_true, y_pred = self._validate_labels_and_predictions(
            y_true,
            y_pred,
        )

        class_names = self._validate_class_names(
            class_names,
            y_true,
            y_pred,
        )

        try:
            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                confusion_matrix,
                classification_report,
            )
        except ImportError as exc:
            raise ImportError(
                "Scikit-learn is required. Install using: pip install scikit-learn"
            ) from exc

        labels = list(range(len(class_names)))

        accuracy = float(
            accuracy_score(y_true, y_pred)
        )

        precision = float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        )

        recall = float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        )

        f1 = float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        per_class = {}

        for class_name in class_names:
            class_metrics = report[class_name]

            per_class[class_name] = {
                "precision": float(class_metrics["precision"]),
                "recall": float(class_metrics["recall"]),
                "f1_score": float(class_metrics["f1-score"]),
                "support": int(class_metrics["support"]),
            }

        results = {
            "task": "image_classification",
            "status": "completed",
            "samples": int(len(y_true)),
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "class_names": class_names,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "per_class_metrics": per_class,
        }

        self.results = results
        self.status = "completed"

        if save_report:
            results["report_path"] = str(
                self.save_report(results, "classification_evaluation.json")
            )

        return results

    @staticmethod
    def _extract_metric(metrics, possible_keys):
        for key in possible_keys:
            if key in metrics:
                value = metrics[key]

                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue

        return None

    def evaluate_detection(
        self,
        model_path,
        data_yaml,
        image_size=640,
        batch_size=4,
        device="cpu",
        workers=0,
        save_report=True,
    ):
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
            raise ValueError("image_size must be a positive integer.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")

        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ValueError("workers must be a non-negative integer.")

        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("Device must be cpu, cuda, or mps.")

        model_path = Path(model_path)
        data_yaml = Path(data_yaml)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        if not data_yaml.is_file():
            raise FileNotFoundError(
                f"Dataset YAML not found: {data_yaml}"
            )

        if data_yaml.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("Dataset configuration must be YAML.")

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required. Install using: pip install ultralytics"
            ) from exc

        self.status = "running"

        try:
            model = YOLO(str(model_path))

            validation = model.val(
                data=str(data_yaml.resolve()),
                imgsz=image_size,
                batch=batch_size,
                device=device,
                workers=workers,
                plots=True,
                verbose=True,
            )

            metrics = validation.results_dict

            map50 = self._extract_metric(
                metrics,
                ["metrics/mAP50(B)", "metrics/mAP50"],
            )

            map50_95 = self._extract_metric(
                metrics,
                ["metrics/mAP50-95(B)", "metrics/mAP50-95"],
            )

            precision = self._extract_metric(
                metrics,
                ["metrics/precision(B)", "metrics/precision"],
            )

            recall = self._extract_metric(
                metrics,
                ["metrics/recall(B)", "metrics/recall"],
            )

            results = {
                "task": "object_detection",
                "status": "completed",
                "model_path": str(model_path.resolve()),
                "dataset_yaml": str(data_yaml.resolve()),
                "precision": precision,
                "recall": recall,
                "mAP50": map50,
                "mAP50_95": map50_95,
                "validation_results": {
                    str(key): (
                        float(value)
                        if isinstance(value, (int, float, np.number))
                        else str(value)
                    )
                    for key, value in metrics.items()
                },
                "plots_directory": str(
                    getattr(validation, "save_dir", "")
                ),
            }

            self.results = results
            self.status = "completed"

            if save_report:
                results["report_path"] = str(
                    self.save_report(
                        results,
                        "detection_evaluation.json",
                    )
                )

            return results

        except Exception:
            self.status = "failed"
            raise

    def save_report(
        self,
        results=None,
        filename="evaluation_report.json",
    ):
        if results is None:
            results = self.results

        if not isinstance(results, dict) or not results:
            raise ValueError("No evaluation results available.")

        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("Filename must be a simple file name.")

        if not filename.lower().endswith(".json"):
            raise ValueError("Evaluation report must use .json extension.")

        output_path = self.output_dir / filename

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, default=str)

        return output_path

    def evaluate(
        self,
        task,
        y_true=None,
        y_pred=None,
        **kwargs,
    ):
        normalized_task = self._validate_task(task)

        if normalized_task == "image_classification":
            return self.evaluate_classification(
                y_true=y_true,
                y_pred=y_pred,
                **kwargs,
            )

        if normalized_task == "object_detection":
            return self.evaluate_detection(**kwargs)

        raise ValueError("Unsupported evaluation task.")
