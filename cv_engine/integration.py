
from pathlib import Path
import shutil
import inspect
import json
import re

from cv_engine.dataset_loader import (
    save_uploaded_files,
    extract_dataset_zip,
    scan_dataset,
)
from cv_engine.dataset_analyzer import analyze_dataset, save_analysis_report
from cv_engine.data_validator import validate_dataset
from cv_engine.task_detector import detect_cv_task
from cv_engine.auto_annotator import AutoAnnotator
from cv_engine.data_preprocessor import CVDataPreprocessor


class CVPipeline:
    """
    Integration layer for the Computer Vision Engine.

    Connects:
        Dataset Loading
        Dataset Analysis
        Validation
        Task Detection
        Annotation
        Preprocessing
        Splitting
        Model Selection
        Model Training
        Hyperparameter Tuning
        Evaluation
        Model Comparison
        Model Export
        Prediction
        Package Export
        AutoML Workflow
    """

    def __init__(
        self,
        work_dir="outputs/cv_pipeline",
        device="cpu",
        image_size=(640, 640),
    ):
        self.work_dir = Path(work_dir)
        self.device = device
        self.image_size = image_size

        self.upload_dir = self.work_dir / "uploads"
        self.extracted_dir = self.work_dir / "extracted"
        self.annotation_dir = self.work_dir / "annotations"
        self.preprocessed_dir = self.work_dir / "preprocessed"
        self.split_dir = self.work_dir / "splits"
        self.report_dir = self.work_dir / "reports"
        self.export_dir = self.work_dir / "exports"
        self.package_dir = self.work_dir / "packages"
        self.training_dir = self.work_dir / "training"

        self._create_directories()

        self.dataset_path = None
        self.analysis = None
        self.validation = None
        self.task_result = None
        self.annotation_result = None
        self.preprocessing_result = None
        self.split_result = None

        self.selection_result = None
        self.training_result = None
        self.tuning_result = None
        self.evaluation_result = None
        self.comparison_result = None
        self.export_result = None
        self.prediction_result = None
        self.package_result = None

        self.history = []
        self.automl = None

    def _create_directories(self):
        for directory in (
            self.upload_dir,
            self.extracted_dir,
            self.annotation_dir,
            self.preprocessed_dir,
            self.split_dir,
            self.report_dir,
            self.export_dir,
            self.package_dir,
            self.training_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # GENERAL HELPERS
    # ---------------------------------------------------------

    def _record(self, stage, status, details=None):
        self.history.append({
            "stage": stage,
            "status": status,
            "details": details or {},
        })

    @staticmethod
    def _require_directory(path, name):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"{name} does not exist: {path}"
            )

        if not path.is_dir():
            raise NotADirectoryError(
                f"{name} must be a directory: {path}"
            )

        return path

    @staticmethod
    def _normalize_task(task):
        if not task:
            return None

        task = str(task).strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "classification": "image_classification",
            "image_classification": "image_classification",
            "object_detection": "object_detection",
            "detection": "object_detection",
            "segmentation": "segmentation",
            "image_segmentation": "segmentation",
            "video_classification": "video_classification",
            "object_tracking": "object_tracking",
            "tracking": "object_tracking",
        }

        return aliases.get(task, task)

    @staticmethod
    def _safe_name(value):
        value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value))
        return value.strip("_") or "cv_model"

    @staticmethod
    def _require_success(result, stage):
        if not isinstance(result, dict):
            return

        if result.get("success") is False:
            raise RuntimeError(
                f"{stage} failed: {result.get('error', result)}"
            )

    @staticmethod
    def _extract_model_name(selection):
        """Extract a model identifier from selector output."""

        if isinstance(selection, str):
            return selection

        if not isinstance(selection, dict):
            return None

        preferred_keys = (
            "model_id",
            "model_name",
            "recommended_model",
            "selected_model",
            "name",
            "id",
        )

        for key in preferred_keys:
            value = selection.get(key)

            if isinstance(value, str) and value.strip():
                return value

            if isinstance(value, dict):
                nested = CVPipeline._extract_model_name(value)
                if nested:
                    return nested

        for value in selection.values():
            if isinstance(value, dict):
                nested = CVPipeline._extract_model_name(value)
                if nested:
                    return nested

        return None

    @staticmethod
    def _call_supported(method, values):
        """
        Pass only arguments accepted by a module method.

        This keeps integration compatible with optional parameters
        without silently inventing unsupported arguments.
        """

        signature = inspect.signature(method)

        if any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        ):
            return method(**values)

        accepted = {
            key: value
            for key, value in values.items()
            if key in signature.parameters
        }

        return method(**accepted)

    # ---------------------------------------------------------
    # DATASET LOADING
    # ---------------------------------------------------------

    def upload_dataset(self, uploaded_files, dataset_name="cv_dataset"):
        """Save uploaded images, videos, or ZIP files."""

        if not uploaded_files:
            raise ValueError("No files were provided.")

        dataset_path, upload_report = save_uploaded_files(
            uploaded_files=uploaded_files,
            dataset_name=dataset_name,
        )

        self.dataset_path = Path(dataset_path)

        self._record(
            "dataset_loading",
            "completed",
            {
                "dataset_path": str(self.dataset_path),
                "upload_report": upload_report,
            },
        )

        return {
            "dataset_path": str(self.dataset_path),
            "upload_report": upload_report,
        }

    def load_dataset_directory(self, dataset_path):
        """Load an existing local dataset directory."""

        self.dataset_path = self._require_directory(
            dataset_path,
            "Dataset",
        )

        self._record(
            "dataset_loading",
            "completed",
            {"dataset_path": str(self.dataset_path)},
        )

        return {
            "success": True,
            "dataset_path": str(self.dataset_path),
            "dataset_summary": scan_dataset(self.dataset_path),
        }

    def extract_archives(self, activate_extracted=True):
        """
        Extract ZIP archives.

        If exactly one archive is extracted successfully, it can
        automatically become the active dataset.
        """

        if self.dataset_path is None:
            raise RuntimeError(
                "Load a dataset before extracting archives."
            )

        scan_result = scan_dataset(self.dataset_path)
        archive_results = []
        successful_directories = []

        for index, archive_path in enumerate(scan_result["archives"]):
            archive_path = Path(archive_path)
            destination = self.extracted_dir / f"archive_{index}"

            if destination.exists():
                shutil.rmtree(destination)

            result = extract_dataset_zip(
                zip_path=archive_path,
                output_dir=destination,
            )

            archive_results.append({
                "archive": str(archive_path),
                "result": result,
            })

            if result.get("success"):
                successful_directories.append(destination)

                self._record(
                    "archive_extraction",
                    "completed",
                    {
                        "archive": str(archive_path),
                        "extracted_count": result.get(
                            "extracted_count", 0
                        ),
                    },
                )
            else:
                self._record(
                    "archive_extraction",
                    "failed",
                    {
                        "archive": str(archive_path),
                        "result": result,
                    },
                )

        if activate_extracted and len(successful_directories) == 1:
            self.dataset_path = successful_directories[0]

        return {
            "archives": archive_results,
            "active_dataset_path": (
                str(self.dataset_path)
                if self.dataset_path else None
            ),
        }

    # ---------------------------------------------------------
    # ANALYSIS / VALIDATION / TASK DETECTION
    # ---------------------------------------------------------

    def analyze(self, detect_duplicates=True):
        if self.dataset_path is None:
            raise RuntimeError(
                "Load a dataset before analysis."
            )

        self.analysis = analyze_dataset(
            self.dataset_path,
            detect_duplicates=detect_duplicates,
        )

        report_path = self.report_dir / "dataset_analysis.json"

        save_analysis_report(
            self.analysis,
            output_path=report_path,
        )

        self._record(
            "dataset_analysis",
            "completed",
            {
                "report_path": str(report_path),
                "summary": self.analysis.get("summary", {}),
            },
        )

        return {
            "analysis": self.analysis,
            "report_path": str(report_path),
        }

    def validate(self):
        if self.dataset_path is None:
            raise RuntimeError(
                "Load a dataset before validation."
            )

        self.validation = validate_dataset(self.dataset_path)

        self._record(
            "dataset_validation",
            "completed" if self.validation.get("valid") else "warning",
            {
                "readiness": self.validation.get("readiness"),
                "errors": self.validation.get("errors", []),
                "warnings": self.validation.get("warnings", []),
            },
        )

        return self.validation

    def detect_task(self):
        if self.dataset_path is None:
            raise RuntimeError(
                "Load a dataset before task detection."
            )

        self.task_result = detect_cv_task(self.dataset_path)

        self._record(
            "task_detection",
            "completed",
            self.task_result,
        )

        return self.task_result

    # ---------------------------------------------------------
    # ANNOTATION
    # ---------------------------------------------------------

    def auto_annotate(
        self,
        model_path="yolo11n.pt",
        confidence=0.25,
        classes=None,
    ):
        if self.dataset_path is None:
            raise RuntimeError(
                "Load a dataset before annotation."
            )

        if self.task_result is None:
            raise RuntimeError(
                "Detect the task before annotation."
            )

        task = self._normalize_task(
            self.task_result.get("task")
        )

        if task != "object_detection":
            raise ValueError(
                "Automatic bounding-box annotation currently "
                "supports object detection only."
            )

        annotator = AutoAnnotator(
            model_path=model_path,
            device=self.device,
        )

        self.annotation_result = annotator.annotate_dataset(
            dataset_path=self.dataset_path,
            output_dir=self.annotation_dir,
            confidence=confidence,
            classes=classes,
        )

        self._record(
            "annotation",
            "completed" if self.annotation_result.get("success") else "warning",
            self.annotation_result,
        )

        return self.annotation_result

    # ---------------------------------------------------------
    # PREPROCESSING
    # ---------------------------------------------------------

    @staticmethod
    def _organize_preprocessed_output(
        raw_output,
        organized_output,
        has_labels,
    ):
        """
        Separate images and labels while preserving relative paths.
        """

        raw_output = Path(raw_output)
        organized_output = Path(organized_output)

        images_output = organized_output / "images"
        labels_output = organized_output / "labels"

        images_output.mkdir(parents=True, exist_ok=True)

        if has_labels:
            labels_output.mkdir(parents=True, exist_ok=True)

        image_count = 0
        label_count = 0

        image_extensions = {
            ".jpg", ".jpeg", ".png", ".bmp",
            ".webp", ".tif", ".tiff",
        }

        for source in list(raw_output.rglob("*")):
            if not source.is_file():
                continue

            relative = source.relative_to(raw_output)

            if source.suffix.lower() == ".txt" and has_labels:
                destination = labels_output / relative
                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                shutil.move(str(source), str(destination))
                label_count += 1

            elif source.suffix.lower() in image_extensions:
                destination = images_output / relative
                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                shutil.move(str(source), str(destination))
                image_count += 1

        return {
            "images_dir": images_output,
            "labels_dir": labels_output if has_labels else None,
            "image_count": image_count,
            "label_file_count": label_count,
        }

    def preprocess(
        self,
        labels_dir=None,
        resize_mode="letterbox",
        color_mode="RGB",
        output_format="jpg",
    ):
        if self.dataset_path is None:
            raise RuntimeError(
                "Load a dataset before preprocessing."
            )

        raw_output = self.preprocessed_dir / "raw"
        organized_output = self.preprocessed_dir / "dataset"

        for directory in (raw_output, organized_output):
            if directory.exists():
                shutil.rmtree(directory)

        raw_output.mkdir(parents=True, exist_ok=True)

        if labels_dir is None:
            candidate = self.dataset_path / "labels"

            if candidate.is_dir():
                labels_dir = candidate

        preprocessor = CVDataPreprocessor(
            image_size=self.image_size,
            color_mode=color_mode,
            resize_mode=resize_mode,
            output_format=output_format,
        )

        self.preprocessing_result = preprocessor.preprocess_dataset(
            dataset_path=self.dataset_path,
            output_dir=raw_output,
            labels_dir=labels_dir,
        )

        self._require_success(
            self.preprocessing_result,
            "Preprocessing",
        )

        organized = self._organize_preprocessed_output(
            raw_output=raw_output,
            organized_output=organized_output,
            has_labels=labels_dir is not None,
        )

        self.preprocessing_result["organized_dataset"] = {
            "images_dir": str(organized["images_dir"]),
            "labels_dir": (
                str(organized["labels_dir"])
                if organized["labels_dir"] else None
            ),
            "image_count": organized["image_count"],
            "label_file_count": organized["label_file_count"],
        }

        self._record(
            "preprocessing",
            "completed",
            self.preprocessing_result["organized_dataset"],
        )

        return self.preprocessing_result

    # ---------------------------------------------------------
    # DATASET SPLITTING
    # ---------------------------------------------------------

    @staticmethod
    def _has_existing_splits(directory):
        directory = Path(directory)

        return all(
            (directory / name).is_dir()
            for name in ("train", "val")
        )

    def split(
        self,
        task=None,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        seed=42,
    ):
        """
        Split prepared data.

        Existing train/val/test folders are preserved instead of
        randomly splitting them again.
        """

        if self.preprocessing_result is None:
            raise RuntimeError(
                "Preprocess the dataset before splitting."
            )

        organized = self.preprocessing_result["organized_dataset"]

        images_dir = Path(organized["images_dir"])
        labels_dir = organized["labels_dir"]

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        if self._has_existing_splits(images_dir):
            self.split_result = {
                "success": True,
                "dataset_dir": str(images_dir),
                "layout": (
                    "classification"
                    if task == "image_classification"
                    else "existing"
                ),
                "already_split": True,
            }

            self._record(
                "dataset_splitting",
                "preserved_existing_splits",
                self.split_result,
            )

            return self.split_result

        if not (0 < train_ratio < 1):
            raise ValueError("train_ratio must be between 0 and 1.")

        if not (0 <= val_ratio < 1):
            raise ValueError("val_ratio must be between 0 and 1.")

        if not (0 <= test_ratio < 1):
            raise ValueError("test_ratio must be between 0 and 1.")

        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
            raise ValueError(
                "Train, validation, and test ratios must add up to 1."
            )

        if self.split_dir.exists():
            shutil.rmtree(self.split_dir)

        self.split_dir.mkdir(parents=True, exist_ok=True)

        if task == "image_classification":
            split_result = CVDataPreprocessor.split_dataset(
                dataset_path=images_dir,
                output_dir=self.split_dir,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )

            generated_images = self.split_dir / "images"

            if generated_images.exists():
                for split_name in ("train", "val", "test"):
                    source = generated_images / split_name
                    destination = self.split_dir / split_name

                    if source.exists():
                        if destination.exists():
                            shutil.rmtree(destination)

                        shutil.move(
                            str(source),
                            str(destination),
                        )

                shutil.rmtree(generated_images)

            self.split_result = {
                **split_result,
                "dataset_dir": str(self.split_dir),
                "layout": "classification",
            }

        else:
            split_source = self.preprocessed_dir / "split_source"

            if split_source.exists():
                shutil.rmtree(split_source)

            split_source.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copytree(
                images_dir,
                split_source / "images",
                dirs_exist_ok=True,
            )

            if labels_dir and Path(labels_dir).exists():
                shutil.copytree(
                    labels_dir,
                    split_source / "labels",
                    dirs_exist_ok=True,
                )

            split_result = CVDataPreprocessor.split_dataset(
                dataset_path=split_source,
                output_dir=self.split_dir,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )

            self.split_result = {
                **split_result,
                "dataset_dir": str(self.split_dir),
                "layout": "yolo",
            }

        self._record(
            "dataset_splitting",
            "completed",
            self.split_result,
        )

        return self.split_result

    # ---------------------------------------------------------
    # MODEL SELECTION
    # ---------------------------------------------------------

    def select_model(
        self,
        task=None,
        dataset_info=None,
        hardware_info=None,
        prefer_speed=True,
    ):
        from cv_engine.model_selector import CVModelSelector

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        if task is None:
            raise RuntimeError(
                "Detect or provide the CV task before model selection."
            )

        if task not in {
            "image_classification",
            "object_detection",
        }:
            raise NotImplementedError(
                f"Automatic training is not currently integrated "
                f"for task: {task}"
            )

        selector = CVModelSelector()

        self.selection_result = selector.select_model(
            task=task,
            dataset_info=dataset_info or self.analysis,
            hardware_info=hardware_info,
            prefer_speed=prefer_speed,
        )

        self._record(
            "model_selection",
            "completed",
            self.selection_result,
        )

        return self.selection_result

    # ---------------------------------------------------------
    # DATASET HELPERS FOR TRAINING
    # ---------------------------------------------------------

    def _get_training_dataset(self, task):
        if self.split_result is None:
            raise RuntimeError(
                "Split the dataset before model training."
            )

        dataset_dir = Path(
            self.split_result["dataset_dir"]
        )

        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {dataset_dir}"
            )

        if task == "image_classification":
            train_dir = dataset_dir / "train"
            val_dir = dataset_dir / "val"

            if not train_dir.is_dir() or not val_dir.is_dir():
                raise RuntimeError(
                    "Classification training requires train/ and val/ "
                    "folders containing class subfolders."
                )

            return dataset_dir

        return dataset_dir

    def _create_detection_yaml(self, dataset_dir, class_names=None):
        """
        Create a YOLO data.yaml for the current split dataset.

        If class names are not supplied, numeric placeholder names
        are generated from class IDs found in training labels.
        """

        dataset_dir = Path(dataset_dir)

        images_dir = dataset_dir / "images"
        labels_dir = dataset_dir / "labels"

        if not images_dir.is_dir():
            raise FileNotFoundError(
                "YOLO dataset must contain an images/ directory."
            )

        if not labels_dir.is_dir():
            raise FileNotFoundError(
                "YOLO training requires a labels/ directory."
            )

        train_images = images_dir / "train"
        val_images = images_dir / "val"

        if not train_images.is_dir() or not val_images.is_dir():
            raise RuntimeError(
                "YOLO training requires images/train and images/val."
            )

        if class_names is None:
            class_ids = set()

            train_labels = labels_dir / "train"

            if train_labels.exists():
                for label_file in train_labels.rglob("*.txt"):
                    try:
                        for line in label_file.read_text(
                            encoding="utf-8"
                        ).splitlines():
                            parts = line.split()

                            if parts:
                                class_id = int(float(parts[0]))
                                if class_id >= 0:
                                    class_ids.add(class_id)
                    except (ValueError, OSError):
                        continue

            if not class_ids:
                raise ValueError(
                    "Could not determine detection classes. "
                    "Provide class_names explicitly."
                )

            if class_ids != set(range(max(class_ids) + 1)):
                raise ValueError(
                    "Class IDs must be continuous and start from 0. "
                    "Provide the correct class mapping."
                )

            class_names = [
                f"class_{index}"
                for index in range(max(class_ids) + 1)
            ]

        if not isinstance(class_names, (list, tuple)) or not class_names:
            raise ValueError(
                "class_names must be a non-empty list."
            )

        yaml_path = dataset_dir / "data.yaml"

        def yaml_quote(value):
            return json.dumps(str(value))

        names_text = ", ".join(
            yaml_quote(name) for name in class_names
        )

        yaml_content = (
            f"path: {yaml_quote(str(dataset_dir.resolve()))}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            f"nc: {len(class_names)}\n"
            f"names: [{names_text}]\n"
        )

        yaml_path.write_text(
            yaml_content,
            encoding="utf-8",
        )

        return str(yaml_path), list(class_names)

    # ---------------------------------------------------------
    # MODEL TRAINING
    # ---------------------------------------------------------

    def train_model(
        self,
        task=None,
        model_name=None,
        epochs=10,
        batch_size=8,
        learning_rate=0.001,
        image_size=None,
        pretrained=True,
        class_names=None,
        data_yaml=None,
        workers=0,
        **extra_config,
    ):
        from cv_engine.model_trainer import CVModelTrainer

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        if task not in {
            "image_classification",
            "object_detection",
        }:
            raise NotImplementedError(
                f"Training is not integrated for task: {task}"
            )

        if model_name is None:
            model_name = self._extract_model_name(
                self.selection_result
            )

        if not model_name:
            raise ValueError(
                "Provide model_name or run model selection first."
            )

        dataset_dir = self._get_training_dataset(task)

        trainer = CVModelTrainer()

        if task == "image_classification":
            self.training_result = trainer.train_classification(
                dataset_path=str(dataset_dir),
                model_name=model_name,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                image_size=image_size or self.image_size[0],
                device=self.device,
                pretrained=pretrained,
                num_workers=workers,
                **extra_config,
            )

        else:
            if data_yaml is None:
                data_yaml, class_names = self._create_detection_yaml(
                    dataset_dir,
                    class_names=class_names,
                )

            self.training_result = trainer.train_detection(
                data_yaml=str(data_yaml),
                model_name=model_name,
                epochs=epochs,
                batch_size=batch_size,
                image_size=image_size or self.image_size[0],
                device=self.device,
                workers=workers,
                **extra_config,
            )

        self._require_success(
            self.training_result,
            "Model training",
        )

        self._record(
            "model_training",
            "completed",
            self.training_result,
        )

        return self.training_result

    # ---------------------------------------------------------
    # HYPERPARAMETER TUNING
    # ---------------------------------------------------------

    def tune_model(
        self,
        task=None,
        model_name=None,
        epochs=3,
        max_trials=6,
        iterations=10,
        image_size=None,
        batch_size=4,
        class_names=None,
        data_yaml=None,
        search_space=None,
    ):
        from cv_engine.hyperparameter_tuner import (
            CVHyperparameterTuner,
        )

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        if task not in {
            "image_classification",
            "object_detection",
        }:
            raise NotImplementedError(
                f"Tuning is not integrated for task: {task}"
            )

        if model_name is None:
            model_name = self._extract_model_name(
                self.selection_result
            )

        if not model_name:
            raise ValueError(
                "Provide model_name or select a model first."
            )

        dataset_dir = self._get_training_dataset(task)
        tuner = CVHyperparameterTuner()

        if task == "image_classification":
            self.tuning_result = tuner.tune_classification(
                dataset_path=str(dataset_dir),
                model_name=model_name,
                search_space=search_space,
                epochs=epochs,
                max_trials=max_trials,
                device=self.device,
            )

        else:
            if data_yaml is None:
                data_yaml, _ = self._create_detection_yaml(
                    dataset_dir,
                    class_names=class_names,
                )

            self.tuning_result = tuner.tune_detection(
                data_yaml=str(data_yaml),
                model_name=model_name,
                epochs=epochs,
                iterations=iterations,
                image_size=image_size or self.image_size[0],
                batch_size=batch_size,
                device=self.device,
                search_space=search_space,
            )

        self._record(
            "hyperparameter_tuning",
            "completed",
            self.tuning_result,
        )

        return self.tuning_result

    # ---------------------------------------------------------
    # MODEL EVALUATION
    # ---------------------------------------------------------

    def evaluate_model(
        self,
        task=None,
        y_true=None,
        y_pred=None,
        class_names=None,
        model_path=None,
        data_yaml=None,
        image_size=None,
        batch_size=4,
        workers=0,
    ):
        from cv_engine.model_evaluator import CVModelEvaluator

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        evaluator = CVModelEvaluator()

        if task == "image_classification":
            if y_true is None or y_pred is None:
                raise ValueError(
                    "Classification evaluation requires y_true and "
                    "y_pred. Validation prediction generation must "
                    "provide these arrays."
                )

            self.evaluation_result = evaluator.evaluate_classification(
                y_true=y_true,
                y_pred=y_pred,
                class_names=class_names,
            )

        elif task == "object_detection":
            if model_path is None and self.training_result:
                model_path = self.training_result.get(
                    "best_model_path"
                )

            if not model_path:
                raise ValueError(
                    "A trained detection model_path is required."
                )

            if data_yaml is None:
                dataset_dir = self._get_training_dataset(task)

                data_yaml, _ = self._create_detection_yaml(
                    dataset_dir,
                    class_names=class_names,
                )

            self.evaluation_result = evaluator.evaluate_detection(
                model_path=str(model_path),
                data_yaml=str(data_yaml),
                image_size=image_size or self.image_size[0],
                batch_size=batch_size,
                device=self.device,
                workers=workers,
            )

        else:
            raise NotImplementedError(
                f"Evaluation is not integrated for task: {task}"
            )

        self._record(
            "evaluation",
            "completed",
            self.evaluation_result,
        )

        return self.evaluation_result

    # ---------------------------------------------------------
    # MODEL COMPARISON
    # ---------------------------------------------------------

    def compare_models(
        self,
        models,
        task=None,
        custom_weights=None,
    ):
        from cv_engine.model_comparator import CVModelComparator

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        if not isinstance(models, list) or len(models) < 2:
            raise ValueError(
                "Provide at least two evaluated models for comparison."
            )

        comparator = CVModelComparator()

        for model in models:
            if not isinstance(model, dict):
                raise TypeError(
                    "Each model must be a dictionary containing "
                    "its name and evaluation metrics."
                )

            metrics = model.get("metrics") or model.get("evaluation")

            if not isinstance(metrics, dict):
                raise ValueError(
                    "Each model must contain an evaluation metrics dictionary."
                )

            model_name = (
                model.get("model_name")
                or model.get("name")
            )

            if not model_name:
                raise ValueError(
                    "Each model must have a model_name."
                )

            add_method = comparator.add_model

            parameters = inspect.signature(
                add_method
            ).parameters

            possible_values = {
                "model_name": model_name,
                "name": model_name,
                "task": task,
                "metrics": metrics,
                "evaluation": metrics,
                "evaluation_result": metrics,
                "model_path": model.get("model_path"),
                "training_result": model.get("training_result"),
            }

            accepted = {
                key: value
                for key, value in possible_values.items()
                if key in parameters and value is not None
            }

            add_method(**accepted)

        self.comparison_result = comparator.compare(
            task=task,
            custom_weights=custom_weights,
        )

        self._record(
            "model_comparison",
            "completed",
            self.comparison_result,
        )

        return self.comparison_result

    # ---------------------------------------------------------
    # MODEL EXPORT
    # ---------------------------------------------------------

    def export_model(
        self,
        model_path=None,
        model_name=None,
        task=None,
        framework="pytorch",
        metrics=None,
        model_config=None,
        class_names=None,
        description="",
        version="1.0.0",
    ):
        from cv_engine.model_exporter import CVModelExporter

        if task is None:
            task = (self.task_result or {}).get("task")

        task = self._normalize_task(task)

        if model_path is None and self.training_result:
            model_path = self.training_result.get(
                "best_model_path"
            )

        if not model_path:
            raise ValueError(
                "A trained model_path is required for export."
            )

        if model_name is None:
            model_name = self._extract_model_name(
                self.selection_result
            ) or Path(model_path).stem

        exporter = CVModelExporter(
            output_dir=self.export_dir,
        )

        self.export_result = exporter.export_model(
            model_path=model_path,
            model_name=model_name,
            task=task,
            framework=framework,
            metrics=metrics or self.evaluation_result,
            model_config=model_config,
            class_names=class_names,
            description=description,
            version=version,
        )

        self._record(
            "model_export",
            "completed",
            self.export_result,
        )

        return self.export_result

    # ---------------------------------------------------------
    # PREDICTION
    # ---------------------------------------------------------

    def load_prediction_model(
        self,
        model_path,
        task="object_detection",
        class_names=None,
    ):
        from cv_engine.prediction_engine import (
            CVPredictionEngine,
        )

        task = self._normalize_task(task)

        self.prediction_engine = CVPredictionEngine(
            device=self.device,
        )

        self.prediction_engine.load_model(
            model_path=model_path,
            task=task,
            class_names=class_names,
        )

        return {
            "success": True,
            "model_path": str(model_path),
            "task": task,
        }

    def predict_image(
        self,
        image,
        confidence=0.25,
        image_size=None,
        output_path=None,
    ):
        if not hasattr(self, "prediction_engine"):
            raise RuntimeError(
                "Load a prediction model before prediction."
            )

        self.prediction_result = (
            self.prediction_engine.predict_image(
                image=image,
                confidence=confidence,
                image_size=image_size or self.image_size[0],
                output_path=output_path,
            )
        )

        self._record(
            "prediction",
            "completed",
            {"prediction_type": "image"},
        )

        return self.prediction_result

    def predict_video(
        self,
        video_path,
        output_path,
        confidence=0.25,
        image_size=None,
        frame_skip=1,
        max_frames=None,
    ):
        if not hasattr(self, "prediction_engine"):
            raise RuntimeError(
                "Load a prediction model before prediction."
            )

        self.prediction_result = (
            self.prediction_engine.predict_video(
                video_path=video_path,
                output_path=output_path,
                confidence=confidence,
                image_size=image_size or self.image_size[0],
                frame_skip=frame_skip,
                max_frames=max_frames,
            )
        )

        self._record(
            "prediction",
            "completed",
            {"prediction_type": "video"},
        )

        return self.prediction_result

    # ---------------------------------------------------------
    # COMPLETE MODEL PACKAGE
    # ---------------------------------------------------------

    def create_model_package(
        self,
        export_dir=None,
        package_name=None,
        include_readme=True,
        include_prediction_script=True,
    ):
        from cv_engine.package_exporter import (
            CVPackageExporter,
        )

        if export_dir is None:
            if not self.export_result:
                raise RuntimeError(
                    "Export a model before creating its package."
                )

            export_dir = (
                self.export_result.get("export_path")
                or self.export_result.get("output_path")
            )

        if not export_dir:
            raise ValueError(
                "A valid model export directory is required."
            )

        exporter = CVPackageExporter(
            output_dir=self.package_dir,
        )

        self.package_result = exporter.create_package(
            export_dir=export_dir,
            package_name=package_name,
            include_readme=include_readme,
            include_prediction_script=include_prediction_script,
        )

        self._record(
            "package_export",
            "completed",
            self.package_result,
        )

        return self.package_result

    # ---------------------------------------------------------
    # AUTOML WORKFLOW INTEGRATION
    # ---------------------------------------------------------

    def create_automl(self):
        """
        Create the existing CVAutoML orchestrator and register
        handlers that connect to this CVPipeline instance.

        Optional stages can be skipped by omitting them from
        run_automl(stages=[...]).
        """

        from cv_engine.automl import CVAutoML

        self.automl = CVAutoML()

        handlers = {
            "dataset_analysis": self._automl_analysis,
            "dataset_validation": self._automl_validation,
            "task_detection": self._automl_task_detection,
            "annotation": self._automl_annotation,
            "preprocessing": self._automl_preprocessing,
            "model_selection": self._automl_model_selection,
            "model_training": self._automl_training,
            "hyperparameter_tuning": self._automl_tuning,
            "evaluation": self._automl_evaluation,
            "model_comparison": self._automl_comparison,
            "model_export": self._automl_export,
            "prediction": self._automl_prediction,
            "package_export": self._automl_package,
        }

        for stage, handler in handlers.items():
            self.automl.register_step(
                stage,
                handler,
            )

        return self.automl

    def _automl_analysis(self, context):
        return self.analyze(
            detect_duplicates=context.get(
                "detect_duplicates", True
            )
        )

    def _automl_validation(self, context):
        return self.validate()

    def _automl_task_detection(self, context):
        return self.detect_task()

    def _automl_annotation(self, context):
        config = context.get("annotation_config")

        if not config or not config.get("enabled", False):
            return {"status": "skipped", "reason": "Annotation disabled."}

        return self.auto_annotate(
            model_path=config.get("model_path", "yolo11n.pt"),
            confidence=config.get("confidence", 0.25),
            classes=config.get("classes"),
        )

    def _automl_preprocessing(self, context):
        config = context.get("preprocessing_config", {})

        return self.preprocess(
            labels_dir=config.get("labels_dir"),
            resize_mode=config.get("resize_mode", "letterbox"),
            color_mode=config.get("color_mode", "RGB"),
            output_format=config.get("output_format", "jpg"),
        )

    def _automl_model_selection(self, context):
        config = context.get("selection_config", {})

        return self.select_model(
            task=config.get("task"),
            dataset_info=config.get("dataset_info"),
            hardware_info=config.get("hardware_info"),
            prefer_speed=config.get("prefer_speed", True),
        )

    def _automl_training(self, context):
        config = context.get("training_config", {})

        return self.train_model(**config)

    def _automl_tuning(self, context):
        config = context.get("tuning_config")

        if not config or not config.get("enabled", False):
            return {"status": "skipped", "reason": "Tuning disabled."}

        config = {
            key: value
            for key, value in config.items()
            if key != "enabled"
        }

        return self.tune_model(**config)

    def _automl_evaluation(self, context):
        config = context.get("evaluation_config", {})

        return self.evaluate_model(**config)

    def _automl_comparison(self, context):
        config = context.get("comparison_config")

        if not config or not config.get("models"):
            return {
                "status": "skipped",
                "reason": "At least two evaluated models are required.",
            }

        return self.compare_models(**config)

    def _automl_export(self, context):
        config = context.get("export_config", {})

        return self.export_model(**config)

    def _automl_prediction(self, context):
        config = context.get("prediction_config")

        if not config or not config.get("enabled", False):
            return {"status": "skipped", "reason": "Prediction disabled."}

        model_path = config.get("model_path")

        if not model_path:
            raise ValueError(
                "prediction_config.model_path is required."
            )

        self.load_prediction_model(
            model_path=model_path,
            task=config.get(
                "task",
                (self.task_result or {}).get("task", "object_detection"),
            ),
            class_names=config.get("class_names"),
        )

        if config.get("video_path"):
            return self.predict_video(
                video_path=config["video_path"],
                output_path=config["output_path"],
                confidence=config.get("confidence", 0.25),
                image_size=config.get("image_size"),
                frame_skip=config.get("frame_skip", 1),
                max_frames=config.get("max_frames"),
            )

        if config.get("image") is not None:
            return self.predict_image(
                image=config["image"],
                confidence=config.get("confidence", 0.25),
                image_size=config.get("image_size"),
                output_path=config.get("output_path"),
            )

        return {
            "status": "skipped",
            "reason": "No image or video was provided.",
        }

    def _automl_package(self, context):
        config = context.get("package_config", {})

        return self.create_model_package(
            export_dir=config.get("export_dir"),
            package_name=config.get("package_name"),
            include_readme=config.get("include_readme", True),
            include_prediction_script=config.get(
                "include_prediction_script", True
            ),
        )

    def run_automl(
        self,
        stages=None,
        context=None,
        stop_on_error=True,
    ):
        """
        Run selected registered AutoML stages.

        Dataset loading and splitting are intentionally explicit:
        load the dataset and prepare its splits before starting
        model training stages.
        """

        if self.automl is None:
            self.create_automl()

        return self.automl.run_workflow(
            stages=stages,
            context=context or {},
            stop_on_error=stop_on_error,
        )

    # ---------------------------------------------------------
    # STATUS
    # ---------------------------------------------------------

    def get_status(self):
        return {
            "dataset_path": (
                str(self.dataset_path)
                if self.dataset_path else None
            ),
            "task": self.task_result,
            "stages": list(self.history),

            "analysis_available": self.analysis is not None,
            "validation_available": self.validation is not None,
            "annotation_available": self.annotation_result is not None,
            "preprocessing_available": self.preprocessing_result is not None,
            "split_available": self.split_result is not None,

            "model_selection_available": self.selection_result is not None,
            "training_available": self.training_result is not None,
            "tuning_available": self.tuning_result is not None,
            "evaluation_available": self.evaluation_result is not None,
            "comparison_available": self.comparison_result is not None,
            "export_available": self.export_result is not None,
            "prediction_available": self.prediction_result is not None,
            "package_available": self.package_result is not None,

            "automl_initialized": self.automl is not None,
        }

    # ---------------------------------------------------------
    # RESET
    # ---------------------------------------------------------

    def reset(self, clear_outputs=False):
        self.dataset_path = None
        self.analysis = None
        self.validation = None
        self.task_result = None
        self.annotation_result = None
        self.preprocessing_result = None
        self.split_result = None

        self.selection_result = None
        self.training_result = None
        self.tuning_result = None
        self.evaluation_result = None
        self.comparison_result = None
        self.export_result = None
        self.prediction_result = None
        self.package_result = None

        self.history.clear()
        self.automl = None

        if hasattr(self, "prediction_engine"):
            del self.prediction_engine

        if clear_outputs and self.work_dir.exists():
            shutil.rmtree(self.work_dir)
            self._create_directories()

        return {
            "success": True,
            "outputs_cleared": clear_outputs,
        }
