
from pathlib import Path
import csv
import json
import math


class CVModelComparator:
    """
    Compare trained Computer Vision models and select the best model.

    Supports classification and object detection evaluation metrics.
    """

    METRIC_DIRECTIONS = {
        "accuracy": "max",
        "precision": "max",
        "recall": "max",
        "f1_score": "max",
        "mAP50": "max",
        "mAP50_95": "max",
        "training_time": "min",
        "model_size_mb": "min",
    }

    TASK_METRICS = {
        "image_classification": [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
        ],
        "object_detection": [
            "precision",
            "recall",
            "mAP50",
            "mAP50_95",
        ],
    }

    def __init__(self, output_dir="outputs/cv_comparison"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.models = []
        self.comparison_results = {}
        self.best_model = None

    @staticmethod
    def _normalize_task(task):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task is required.")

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
    def _validate_model(model):
        if not isinstance(model, dict):
            raise ValueError("Each model must be a dictionary.")

        name = model.get("name")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every model must have a valid name.")

        metrics = model.get("metrics")

        if not isinstance(metrics, dict) or not metrics:
            raise ValueError(
                f"Model '{name}' must contain evaluation metrics."
            )

        validated_metrics = {}

        for key, value in metrics.items():
            if value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Metric '{key}' for model '{name}' must be numeric."
                )

            if not math.isfinite(float(value)):
                raise ValueError(
                    f"Metric '{key}' must be finite."
                )

            if value < 0:
                raise ValueError(
                    f"Metric '{key}' cannot be negative."
                )

            if key in {
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "mAP50",
                "mAP50_95",
            } and value > 1:
                raise ValueError(
                    f"Metric '{key}' must be between 0 and 1."
                )

            validated_metrics[key] = float(value)

        if not validated_metrics:
            raise ValueError(
                f"Model '{name}' has no usable metrics."
            )

        return {
            "name": name.strip(),
            "metrics": validated_metrics,
            "model_path": model.get("model_path"),
            "metadata": model.get("metadata", {}),
        }

    def add_model(self, model):
        validated = self._validate_model(model)

        if any(
            existing["name"] == validated["name"]
            for existing in self.models
        ):
            raise ValueError(
                f"Model '{validated['name']}' is already registered."
            )

        self.models.append(validated)

        return validated

    def add_models(self, models):
        if not isinstance(models, (list, tuple)) or not models:
            raise ValueError("Provide a non-empty list of models.")

        added = []

        for model in models:
            added.append(self.add_model(model))

        return added

    def load_evaluation_result(
        self,
        name,
        evaluation_path,
        model_path=None,
    ):
        evaluation_path = Path(evaluation_path)

        if not evaluation_path.is_file():
            raise FileNotFoundError(
                f"Evaluation report not found: {evaluation_path}"
            )

        with evaluation_path.open("r", encoding="utf-8") as file:
            report = json.load(file)

        task = self._normalize_task(report.get("task", ""))

        if task == "image_classification":
            metrics = {
                "accuracy": report.get("accuracy"),
                "precision": report.get("precision_weighted"),
                "recall": report.get("recall_weighted"),
                "f1_score": report.get("f1_weighted"),
            }

        else:
            metrics = {
                "precision": report.get("precision"),
                "recall": report.get("recall"),
                "mAP50": report.get("mAP50"),
                "mAP50_95": report.get("mAP50_95"),
            }

        model = {
            "name": name,
            "metrics": {
                key: value
                for key, value in metrics.items()
                if value is not None
            },
            "model_path": model_path,
            "metadata": {
                "evaluation_report": str(evaluation_path),
                "task": task,
            },
        }

        return self.add_model(model)

    def compare(
        self,
        task,
        custom_weights=None,
    ):
        normalized_task = self._normalize_task(task)

        if len(self.models) < 2:
            raise ValueError(
                "At least two models are required for comparison."
            )

        required_metrics = self.TASK_METRICS[normalized_task]

        if custom_weights is None:
            weights = {
                metric: 1.0
                for metric in required_metrics
            }
        else:
            if not isinstance(custom_weights, dict) or not custom_weights:
                raise ValueError("Custom weights must be a non-empty dictionary.")

            unknown = set(custom_weights) - set(required_metrics)

            if unknown:
                raise ValueError(
                    f"Unsupported comparison weights: {sorted(unknown)}"
                )

            weights = {
                metric: float(custom_weights.get(metric, 1.0))
                for metric in required_metrics
            }

            if any(
                not math.isfinite(weight) or weight <= 0
                for weight in weights.values()
            ):
                raise ValueError(
                    "Comparison weights must be finite and greater than zero."
                )

        scores = []

        for model in self.models:
            metrics = model["metrics"]

            available = [
                metric for metric in required_metrics
                if metric in metrics
            ]

            if not available:
                raise ValueError(
                    f"Model '{model['name']}' has no metrics for {normalized_task}."
                )

            total_weight = sum(weights[metric] for metric in available)

            score = sum(
                metrics[metric] * weights[metric]
                for metric in available
            ) / total_weight

            scores.append({
                "name": model["name"],
                "score": score,
                "metrics": metrics,
                "model_path": model["model_path"],
                "metadata": model["metadata"],
                "metrics_used": available,
            })

        scores.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        for rank, item in enumerate(scores, start=1):
            item["rank"] = rank

        self.best_model = scores[0]

        self.comparison_results = {
            "task": normalized_task,
            "models_compared": len(scores),
            "ranking": scores,
            "best_model": self.best_model,
            "scoring_method": "weighted_average_of_available_metrics",
        }

        return self.comparison_results

    def export_json(self, filename="model_comparison.json"):
        if not self.comparison_results:
            raise ValueError("Run comparison before exporting.")

        if Path(filename).name != filename or not filename.endswith(".json"):
            raise ValueError("Provide a valid JSON filename.")

        path = self.output_dir / filename

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                self.comparison_results,
                file,
                indent=4,
                default=str,
            )

        return path

    def export_csv(self, filename="model_comparison.csv"):
        if not self.comparison_results:
            raise ValueError("Run comparison before exporting.")

        if Path(filename).name != filename or not filename.endswith(".csv"):
            raise ValueError("Provide a valid CSV filename.")

        path = self.output_dir / filename

        rows = self.comparison_results["ranking"]

        columns = [
            "rank",
            "name",
            "score",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "mAP50",
            "mAP50_95",
        ]

        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()

            for row in rows:
                output = {
                    "rank": row["rank"],
                    "name": row["name"],
                    "score": row["score"],
                }

                output.update(row["metrics"])
                writer.writerow(output)

        return path

    def reset(self):
        self.models = []
        self.comparison_results = {}
        self.best_model = None
