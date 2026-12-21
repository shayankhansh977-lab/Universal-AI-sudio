
from pathlib import Path
from itertools import product
import copy
import json
import time

from cv_engine.model_trainer import CVModelTrainer


class CVHyperparameterTuner:
    """
    Hyperparameter tuning for Computer Vision models.

    Classification:
        Tests combinations of learning_rate, batch_size and image_size
        using the existing CVModelTrainer.

    Object detection:
        Uses Ultralytics built-in genetic hyperparameter tuning.

    All experiments and best configurations are saved as JSON.
    """

    CLASSIFICATION_SEARCH_SPACE = {
        "learning_rate": [0.001, 0.0005, 0.0001],
        "batch_size": [4, 8],
        "image_size": [160, 224],
    }

    DETECTION_SEARCH_SPACE = {
        "lr0": [0.001, 0.01],
        "lrf": [0.01, 0.1],
        "momentum": [0.8, 0.937],
        "weight_decay": [0.0005, 0.001],
    }

    def __init__(self, output_dir="outputs/cv_tuning", seed=42):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.seed = seed
        self.experiment_history = []
        self.best_result = None
        self.status = "idle"

    @staticmethod
    def _validate_positive_integer(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    @staticmethod
    def _validate_task(task):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A valid task is required.")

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
    def _validate_search_space(search_space, allowed_keys):
        if not isinstance(search_space, dict) or not search_space:
            raise ValueError("Search space must be a non-empty dictionary.")

        validated = {}

        for key, values in search_space.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported tuning parameter: {key}")

            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(
                    f"Search values for '{key}' must be a non-empty list."
                )

            if any(value is None for value in values):
                raise ValueError(
                    f"Search values for '{key}' cannot contain None."
                )

            validated[key] = list(values)

        return validated

    @staticmethod
    def _validate_learning_rates(search_space):
        if "learning_rate" in search_space:
            for value in search_space["learning_rate"]:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or value <= 0
                ):
                    raise ValueError(
                        "All learning rates must be greater than zero."
                    )

    @staticmethod
    def _validate_batch_sizes(search_space):
        if "batch_size" in search_space:
            for value in search_space["batch_size"]:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 1
                ):
                    raise ValueError(
                        "All batch sizes must be positive integers."
                    )

    @staticmethod
    def _validate_image_sizes(search_space):
        if "image_size" in search_space:
            for value in search_space["image_size"]:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 1
                ):
                    raise ValueError(
                        "All image sizes must be positive integers."
                    )

    @staticmethod
    def _validate_detection_space(search_space):
        for key in ("lr0", "lrf", "momentum", "weight_decay"):
            if key not in search_space:
                continue

            for value in search_space[key]:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or value < 0
                ):
                    raise ValueError(
                        f"Detection parameter '{key}' must be non-negative."
                    )

    @staticmethod
    def _combinations(search_space, max_trials):
        keys = list(search_space.keys())
        values = [search_space[key] for key in keys]

        combinations = [
            dict(zip(keys, combination))
            for combination in product(*values)
        ]

        return combinations[:max_trials]

    def _save_results(self, filename="tuning_results.json"):
        output_path = self.output_dir / filename

        payload = {
            "status": self.status,
            "total_experiments": len(self.experiment_history),
            "best_result": self.best_result,
            "experiments": self.experiment_history,
        }

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4, default=str)

        return output_path

    def tune_classification(
        self,
        dataset_path,
        model_name="mobilenet_v3_small",
        search_space=None,
        epochs=3,
        max_trials=6,
        device="cpu",
        pretrained=True,
    ):
        self._validate_positive_integer(epochs, "epochs")
        self._validate_positive_integer(max_trials, "max_trials")

        task = "image_classification"

        default_space = copy.deepcopy(
            self.CLASSIFICATION_SEARCH_SPACE
        )

        search_space = search_space or default_space

        search_space = self._validate_search_space(
            search_space,
            {
                "learning_rate",
                "batch_size",
                "image_size",
            },
        )

        self._validate_learning_rates(search_space)
        self._validate_batch_sizes(search_space)
        self._validate_image_sizes(search_space)

        combinations = self._combinations(
            search_space,
            max_trials,
        )

        self.experiment_history = []
        self.best_result = None
        self.status = "running"

        started_at = time.time()

        try:
            for index, parameters in enumerate(combinations, start=1):
                trial_dir = (
                    self.output_dir
                    / "classification"
                    / f"trial_{index}"
                )

                trial_trainer = CVModelTrainer(
                    output_dir=trial_dir,
                    seed=self.seed,
                )

                trial_started = time.time()

                try:
                    result = trial_trainer.train_classification(
                        dataset_path=dataset_path,
                        model_name=model_name,
                        epochs=epochs,
                        batch_size=parameters.get("batch_size", 8),
                        learning_rate=parameters.get(
                            "learning_rate", 0.001
                        ),
                        image_size=parameters.get("image_size", 224),
                        device=device,
                        pretrained=pretrained,
                    )

                    accuracy = float(
                        result["best_validation_accuracy"]
                    )

                    trial = {
                        "trial": index,
                        "status": "completed",
                        "parameters": parameters,
                        "validation_accuracy": accuracy,
                        "training_result": result,
                        "elapsed_seconds": round(
                            time.time() - trial_started, 2
                        ),
                    }

                except Exception as exc:
                    trial = {
                        "trial": index,
                        "status": "failed",
                        "parameters": parameters,
                        "error": str(exc),
                        "elapsed_seconds": round(
                            time.time() - trial_started, 2
                        ),
                    }

                self.experiment_history.append(trial)

                if trial["status"] == "completed":
                    if (
                        self.best_result is None
                        or trial["validation_accuracy"]
                        > self.best_result["validation_accuracy"]
                    ):
                        self.best_result = trial

                self._save_results()

            completed = [
                item for item in self.experiment_history
                if item["status"] == "completed"
            ]

            if not completed:
                raise RuntimeError(
                    "All classification tuning experiments failed."
                )

            self.status = "completed"

        except Exception:
            self.status = "failed"
            self._save_results()
            raise

        result_path = self._save_results()

        return {
            "task": task,
            "status": self.status,
            "total_experiments": len(self.experiment_history),
            "completed_experiments": len(completed),
            "failed_experiments": (
                len(self.experiment_history) - len(completed)
            ),
            "best_parameters": self.best_result["parameters"],
            "best_validation_accuracy": (
                self.best_result["validation_accuracy"]
            ),
            "best_model_path": (
                self.best_result["training_result"]["best_model_path"]
            ),
            "best_experiment": self.best_result,
            "experiments": copy.deepcopy(self.experiment_history),
            "results_file": str(result_path),
            "elapsed_seconds": round(time.time() - started_at, 2),
        }

    def tune_detection(
        self,
        data_yaml,
        model_name="yolo11n.pt",
        epochs=30,
        iterations=10,
        image_size=640,
        batch_size=4,
        device="cpu",
        search_space=None,
    ):
        self._validate_positive_integer(epochs, "epochs")
        self._validate_positive_integer(iterations, "iterations")
        self._validate_positive_integer(image_size, "image_size")
        self._validate_positive_integer(batch_size, "batch_size")

        search_space = search_space or copy.deepcopy(
            self.DETECTION_SEARCH_SPACE
        )

        search_space = self._validate_search_space(
            search_space,
            {
                "lr0",
                "lrf",
                "momentum",
                "weight_decay",
            },
        )

        self._validate_detection_space(search_space)

        yaml_path = Path(data_yaml)

        if not yaml_path.is_file():
            raise FileNotFoundError(
                f"Detection dataset YAML not found: {yaml_path}"
            )

        if yaml_path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("Detection dataset must be a YAML file.")

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required. Install using: pip install ultralytics"
            ) from exc

        model_path = Path(model_name)

        if model_path.suffix.lower() != ".pt" or "/" in model_name or "\\" in model_name:
            raise ValueError(
                "Use a supported YOLO model name such as yolo11n.pt."
            )

        model_dir = self.output_dir / "detection"
        model_dir.mkdir(parents=True, exist_ok=True)

        model = YOLO(model_name)

        self.experiment_history = []
        self.best_result = None
        self.status = "running"

        started_at = time.time()

        try:
            tune_result = model.tune(
                data=str(yaml_path.resolve()),
                epochs=epochs,
                iterations=iterations,
                imgsz=image_size,
                batch=batch_size,
                device=device,
                optimizer="AdamW",
                project=str(model_dir.resolve()),
                name="hyperparameter_tuning",
                exist_ok=True,
                plots=True,
                save=True,
                **{
                    key: values
                    for key, values in search_space.items()
                },
            )

            self.status = "completed"

            result_directory = (
                model_dir / "hyperparameter_tuning"
            )

            best_yaml = (
                result_directory / "best_hyperparameters.yaml"
            )

            result = {
                "task": "object_detection",
                "status": self.status,
                "model_name": model_name,
                "iterations": iterations,
                "epochs_per_iteration": epochs,
                "best_hyperparameters_path": (
                    str(best_yaml) if best_yaml.exists() else None
                ),
                "tuning_directory": str(result_directory),
                "tuning_result": str(tune_result),
                "elapsed_seconds": round(
                    time.time() - started_at, 2
                ),
            }

            self.experiment_history = [result]
            self.best_result = result

        except Exception:
            self.status = "failed"
            self._save_results()
            raise

        result_path = self._save_results(
            "detection_tuning_results.json"
        )

        result["results_file"] = str(result_path)

        return result

    def tune(
        self,
        task,
        dataset_path,
        model_name=None,
        **kwargs,
    ):
        normalized_task = self._validate_task(task)

        if normalized_task == "image_classification":
            return self.tune_classification(
                dataset_path=dataset_path,
                model_name=model_name or "mobilenet_v3_small",
                **kwargs,
            )

        if normalized_task == "object_detection":
            return self.tune_detection(
                data_yaml=dataset_path,
                model_name=model_name or "yolo11n.pt",
                **kwargs,
            )

        raise ValueError("Unsupported tuning task.")
