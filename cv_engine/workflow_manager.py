
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone
from cv_engine.auto_dataset_builder import CVAutoDatasetBuilder
from cv_engine.model_trainer import CVModelTrainer
from cv_engine.model_evaluator import CVModelEvaluator
from cv_engine.model_exporter import CVModelExporter
from cv_engine.package_exporter import CVPackageExporter

class CVWorkflowManager:
    """Manage the complete raw dataset to trained model workflow."""
    def __init__(self, work_dir="outputs/cv_workflow", device="cpu"):
        self.work_dir = Path(work_dir).resolve()
        self.device = device
        self.dataset_dir = self.work_dir / "datasets"
        self.training_dir = self.work_dir / "training"
        self.evaluation_dir = self.work_dir / "evaluation"
        self.export_dir = self.work_dir / "exports"
        self.package_dir = self.work_dir / "packages"
        self.annotation_dir = self.work_dir / "annotations"
        self.state_path = self.work_dir / "workflow_state.json"
        self._create_directories()
        self.state = self._load_state()

    def _create_directories(self):
        directories = [
            self.work_dir,
            self.dataset_dir,
            self.training_dir,
            self.evaluation_dir,
            self.export_dir,
            self.package_dir,
            self.annotation_dir,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _default_state():
        return {
            "status": "not_started",
            "dataset_dir": None,
            "data_yaml": None,
            "dataset_report": None,
            "training_result": None,
            "best_model_path": None,
            "evaluation_result": None,
            "export_result": None,
            "package_result": None,
            "updated_at": None,
        }

    def _load_state(self):
        if not self.state_path.exists():
            return self._default_state()
        try:
            with self.state_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                return self._default_state()
            return {**self._default_state(), **data}
        except (OSError, json.JSONDecodeError):
            return self._default_state()

    def _save_state(self):
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary_path = self.state_path.with_suffix(".tmp")
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(self.state, file, indent=2, default=str)
        temporary_path.replace(self.state_path)

    @staticmethod
    def _require_path(path, name):
        if not path:
            raise FileNotFoundError(f"{name} was not provided.")
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"{name} does not exist: {resolved}")
        return resolved

    def prepare_dataset(
        self,
        raw_dataset_path,
        confidence=0.25,
        val_ratio=0.20,
        test_ratio=0.10,
        model_path="yolo11n.pt",
        project_name="custom_dataset",
        classes=None,
        checkpoint_interval=25,
    ):
        raw_path = self._require_path(raw_dataset_path, "Raw dataset")
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be greater than 0 and at most 1.")
        if val_ratio < 0 or test_ratio < 0:
            raise ValueError("Validation and test ratios cannot be negative.")
        if val_ratio + test_ratio >= 1:
            raise ValueError("Validation and test ratios must total less than 1.")
        if checkpoint_interval < 1:
            raise ValueError("Checkpoint interval must be at least 1.")
        builder = CVAutoDatasetBuilder(
            output_dir=str(self.dataset_dir),
            model_path=model_path,
            device=self.device,
            checkpoint_interval=checkpoint_interval,
        )
        result = builder.build(
            dataset_path=str(raw_path),
            confidence=confidence,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            project_name=project_name,
            classes=classes,
        )
        if not isinstance(result, dict):
            raise RuntimeError("Dataset builder returned an invalid result.")
        if result.get("success") is False:
            raise RuntimeError(result.get("error", "Dataset preparation failed."))
        dataset_dir = result.get("dataset_dir")
        data_yaml = result.get("data_yaml") or result.get("yaml_path")
        report_path = result.get("report_path")
        if not dataset_dir:
            raise RuntimeError("Dataset builder did not return dataset_dir.")
        dataset_dir = self._require_path(dataset_dir, "Generated dataset")
        if not data_yaml:
            possible_yaml = dataset_dir / "data.yaml"
            data_yaml = str(possible_yaml) if possible_yaml.exists() else None
        data_yaml = self._require_path(data_yaml, "Dataset YAML")
        self.state.update({
            "status": "dataset_ready",
            "dataset_dir": str(dataset_dir),
            "data_yaml": str(data_yaml),
            "dataset_report": str(report_path) if report_path else None,
            "training_result": None,
            "best_model_path": None,
            "evaluation_result": None,
            "export_result": None,
            "package_result": None,
        })
        self._save_state()
        return {
            "success": True,
            "dataset_dir": str(dataset_dir),
            "data_yaml": str(data_yaml),
            "report_path": str(report_path) if report_path else None,
            "result": result,
        }

    def train_model(
        self,
        model_name="yolo11n.pt",
        epochs=50,
        batch_size=4,
        image_size=640,
        workers=0,
        resume_from=None,
        project_name="custom_training",
    ):
        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")
        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")
        if image_size < 32:
            raise ValueError("Image size must be at least 32.")
        if workers < 0:
            raise ValueError("Workers cannot be negative.")
        data_yaml = self._require_path(
            self.state.get("data_yaml"),
            "Prepared dataset YAML",
        )
        trainer = CVModelTrainer(
            output_dir=str(self.training_dir),
            seed=42,
        )
        result = trainer.train_detection(
            data_yaml=str(data_yaml),
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            image_size=image_size,
            device=self.device,
            workers=workers,
            resume_from=resume_from,
            project_name=project_name,
        )
        if not isinstance(result, dict):
            raise RuntimeError("Model trainer returned an invalid result.")
        best_model = self._require_path(
            result.get("best_model_path"),
            "Best trained model",
        )
        self.state.update({
            "status": "model_trained",
            "training_result": result,
            "best_model_path": str(best_model),
            "evaluation_result": None,
            "export_result": None,
            "package_result": None,
        })
        self._save_state()
        return {
            "success": True,
            "best_model_path": str(best_model),
            "result": result,
        }

    def evaluate_model(
        self,
        model_path=None,
        image_size=640,
        batch_size=4,
        workers=0,
    ):
        if image_size < 32:
            raise ValueError("Image size must be at least 32.")
        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")
        if workers < 0:
            raise ValueError("Workers cannot be negative.")
        selected_model = model_path or self.state.get("best_model_path")
        selected_model = self._require_path(selected_model, "Trained model")
        data_yaml = self._require_path(
            self.state.get("data_yaml"),
            "Prepared dataset YAML",
        )
        evaluator = CVModelEvaluator(
            output_dir=str(self.evaluation_dir),
        )
        result = evaluator.evaluate_detection(
            model_path=str(selected_model),
            data_yaml=str(data_yaml),
            image_size=image_size,
            batch_size=batch_size,
            device=self.device,
            workers=workers,
            save_report=True,
        )
        if not isinstance(result, dict):
            raise RuntimeError("Model evaluator returned an invalid result.")
        self.state.update({
            "status": "model_evaluated",
            "evaluation_result": result,
        })
        self._save_state()
        return {
            "success": True,
            "result": result,
        }

    def export_model(self, model_path=None, model_name="custom_yolo_model"):
        selected_model = model_path or self.state.get("best_model_path")
        selected_model = self._require_path(selected_model, "Trained model")
        exporter = CVModelExporter(output_dir=str(self.export_dir))
        result = exporter.export_model(
            model_path=str(selected_model),
            model_name=model_name,
            task="object_detection",
            framework="ultralytics",
            metrics=self.state.get("evaluation_result"),
            model_config={
                "device": self.device,
                "source_dataset": self.state.get("dataset_dir"),
            },
        )
        if not isinstance(result, dict):
            raise RuntimeError("Model exporter returned an invalid result.")
        if result.get("success") is False:
            raise RuntimeError(result.get("error", "Model export failed."))
        export_path = result.get("export_dir") or result.get("output_dir")
        export_path = self._require_path(export_path, "Export directory")
        self.state.update({
            "status": "model_exported",
            "export_result": result,
            "package_result": None,
        })
        self._save_state()
        return {
            "success": True,
            "export_dir": str(export_path),
            "result": result,
        }

    def create_package(self, export_dir=None, package_name="custom_yolo_package"):
        export_result = self.state.get("export_result") or {}
        selected_export = (
            export_dir
            or export_result.get("export_dir")
            or export_result.get("output_dir")
        )
        selected_export = self._require_path(
            selected_export,
            "Exported model directory",
        )
        exporter = CVPackageExporter(output_dir=str(self.package_dir))
        result = exporter.create_package(
            export_dir=str(selected_export),
            package_name=package_name,
            task="object_detection",
            framework="ultralytics",
        )
        if not isinstance(result, dict):
            raise RuntimeError("Package exporter returned an invalid result.")
        if result.get("success") is False:
            raise RuntimeError(result.get("error", "Package creation failed."))
        zip_path = self._require_path(
            result.get("zip_path"),
            "Export package",
        )
        self.state.update({
            "status": "package_ready",
            "package_result": result,
        })
        self._save_state()
        return {
            "success": True,
            "zip_path": str(zip_path),
            "result": result,
        }

    def get_status(self):
        return dict(self.state)

    def get_available_model(self):
        model_path = self.state.get("best_model_path")
        if not model_path:
            return None
        path = Path(model_path)
        return str(path) if path.is_file() else None

    def reset_workflow(self, delete_outputs=False):
        self.state = self._default_state()
        self._save_state()
        if delete_outputs:
            directories = [
                self.dataset_dir,
                self.training_dir,
                self.evaluation_dir,
                self.export_dir,
                self.package_dir,
                self.annotation_dir,
            ]
            for directory in directories:
                if directory.exists():
                    shutil.rmtree(directory)
                directory.mkdir(parents=True, exist_ok=True)
        return self.get_status()
