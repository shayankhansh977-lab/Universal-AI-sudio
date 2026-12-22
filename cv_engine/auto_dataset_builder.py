
from pathlib import Path
import hashlib
import json
import random
import shutil

from cv_engine.auto_annotator import AutoAnnotator
from cv_engine.annotation_manager import AnnotationManager
from cv_engine.large_dataset_processor import LargeDatasetProcessor
from cv_engine.dataset_loader import (
    IMAGE_EXTENSIONS,
    validate_image,
)


class CVAutoDatasetBuilder:
    """
    Convert an unlabeled image dataset into a YOLO detection dataset.

    Workflow:
        Raw images
        -> Large Dataset Processor
        -> Resumable auto annotation
        -> Class ID remapping
        -> Train / validation / test split
        -> YOLO data.yaml
        -> Dataset report

    Annotation cache is kept separately so successful annotations
    can be reused when a build is resumed.
    """

    def __init__(
        self,
        output_dir="outputs/cv_auto_dataset",
        model_path="yolo11n.pt",
        device="cpu",
        seed=42,
        checkpoint_interval=25,
    ):
        self.output_dir = Path(output_dir).resolve()
        self.model_path = str(model_path)
        self.device = device
        self.seed = seed
        self.checkpoint_interval = checkpoint_interval

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.annotator = AutoAnnotator(
            model_path=self.model_path,
            device=self.device,
        )

        self.last_result = None
        self.processor = None

    @staticmethod
    def _validate_ratio(value, name):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 < value < 1
        ):
            raise ValueError(
                f"{name} must be greater than 0 and less than 1."
            )

    @staticmethod
    def _validate_confidence(confidence):
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            raise ValueError(
                "confidence must be between 0 and 1."
            )

    @staticmethod
    def _validate_classes(classes):
        if classes is None:
            return

        if not isinstance(classes, (list, tuple)):
            raise ValueError(
                "classes must be a list or tuple."
            )

        if not classes:
            raise ValueError(
                "classes cannot be an empty list."
            )

        for class_id in classes:
            if (
                isinstance(class_id, bool)
                or not isinstance(class_id, int)
                or class_id < 0
            ):
                raise ValueError(
                    "Every class ID must be a non-negative integer."
                )

        if len(set(classes)) != len(classes):
            raise ValueError(
                "Duplicate class IDs are not allowed."
            )

    @staticmethod
    def _validate_project_name(project_name):
        if (
            not isinstance(project_name, str)
            or not project_name.strip()
            or Path(project_name).name != project_name
            or project_name in (".", "..")
        ):
            raise ValueError("Invalid project name.")

    @staticmethod
    def _collect_images(dataset_path):
        dataset_path = Path(dataset_path).resolve()

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        if not dataset_path.is_dir():
            raise NotADirectoryError(
                "Dataset path must be a directory."
            )

        images = sorted(
            (
                path for path in dataset_path.rglob("*")
                if (
                    path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS
                    and validate_image(path)
                )
            ),
            key=lambda path: str(path).lower(),
        )

        if len(images) < 3:
            raise ValueError(
                "At least 3 valid images are required "
                "to create train, validation and test splits."
            )

        return images

    @staticmethod
    def _create_split_counts(
        total,
        val_ratio,
        test_ratio,
    ):
        if val_ratio + test_ratio >= 1:
            raise ValueError(
                "Validation and test ratios must sum to less than 1."
            )

        test_count = max(1, round(total * test_ratio))
        val_count = max(1, round(total * val_ratio))

        train_count = total - val_count - test_count

        if train_count < 1:
            raise ValueError(
                "Not enough images for the requested split ratios."
            )

        return {
            "train": train_count,
            "val": val_count,
            "test": test_count,
        }

    def _create_directories(self, dataset_dir):
        for split in ("train", "val", "test"):
            (dataset_dir / "images" / split).mkdir(
                parents=True,
                exist_ok=True,
            )

            (dataset_dir / "labels" / split).mkdir(
                parents=True,
                exist_ok=True,
            )

    @staticmethod
    def _write_yaml(yaml_path, dataset_dir, class_names):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required. Install it using: "
                "pip install pyyaml"
            ) from exc

        config = {
            "path": str(dataset_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(class_names),
            "names": {
                index: name
                for index, name in enumerate(class_names)
            },
        }

        with yaml_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                config,
                file,
                sort_keys=False,
                allow_unicode=True,
            )

        return config

    @staticmethod
    def _read_manifest(manifest_path):
        """
        Read the latest annotation result for each image.
        """
        records = {}

        manifest_path = Path(manifest_path)

        if not manifest_path.exists():
            return records

        with manifest_path.open(
            "r", encoding="utf-8"
        ) as file:
            for line in file:
                try:
                    record = json.loads(line)
                    image = record.get("image")

                    if image:
                        records[image] = record

                except (json.JSONDecodeError, TypeError):
                    continue

        return records

    @staticmethod
    def _relative_image_path(image_path, source_dir):
        return Path(image_path).resolve().relative_to(
            Path(source_dir).resolve()
        ).as_posix()

    @staticmethod
    def _read_label_rows(label_path, class_mapping):
        """
        Read original YOLO labels and remap class IDs.
        """
        rows = []

        label_path = Path(label_path)

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Annotation label not found: {label_path}"
            )

        with label_path.open(
            "r", encoding="utf-8"
        ) as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid YOLO label at {label_path}, "
                        f"line {line_number}."
                    )

                old_class_id = int(parts[0])

                if old_class_id not in class_mapping:
                    raise ValueError(
                        f"Unknown class ID {old_class_id} "
                        f"in {label_path}."
                    )

                values = [
                    float(value) for value in parts[1:]
                ]

                if not all(
                    0.0 <= value <= 1.0
                    for value in values
                ):
                    raise ValueError(
                        f"Invalid normalized coordinates "
                        f"in {label_path}."
                    )

                if values[2] <= 0 or values[3] <= 0:
                    raise ValueError(
                        f"Invalid bounding box dimensions "
                        f"in {label_path}."
                    )

                rows.append(
                    f"{class_mapping[old_class_id]} "
                    + " ".join(f"{value:.8f}" for value in values)
                )

        return rows

    @staticmethod
    def _write_label(label_path, rows):
        label_path = Path(label_path)

        label_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = label_path.with_suffix(".tmp")

        with temporary_path.open(
            "w", encoding="utf-8"
        ) as file:
            if rows:
                file.write("\n".join(rows) + "\n")

        temporary_path.replace(label_path)

    def _get_cache_dir(
        self,
        source_dir,
        project_name,
        confidence,
        classes,
    ):
        """
        Use a separate cache for different model/settings combinations.
        """
        cache_config = {
            "source": str(Path(source_dir).resolve()),
            "project": project_name,
            "model": self.model_path,
            "device": self.device,
            "confidence": float(confidence),
            "classes": classes,
        }

        fingerprint = hashlib.sha256(
            json.dumps(
                cache_config,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]

        return (
            self.output_dir
            / "_annotation_cache"
            / f"{project_name}_{fingerprint}"
        )

    def build(
        self,
        dataset_path,
        confidence=0.25,
        classes=None,
        val_ratio=0.1,
        test_ratio=0.1,
        project_name="custom_dataset",
        resume=True,
        progress_callback=None,
    ):
        """
        Build an automatically annotated YOLO dataset.

        progress_callback receives processor progress dictionaries.
        """

        self._validate_ratio(val_ratio, "val_ratio")
        self._validate_ratio(test_ratio, "test_ratio")
        self._validate_confidence(confidence)
        self._validate_classes(classes)
        self._validate_project_name(project_name)

        if val_ratio + test_ratio >= 1:
            raise ValueError(
                "val_ratio + test_ratio must be less than 1."
            )

        source_dir = Path(dataset_path).resolve()

        images = self._collect_images(source_dir)

        dataset_dir = self.output_dir / project_name

        # Keep annotation cache outside the generated dataset.
        cache_dir = self._get_cache_dir(
            source_dir=source_dir,
            project_name=project_name,
            confidence=confidence,
            classes=classes,
        )

        self.annotator.load_model()

        self.processor = LargeDatasetProcessor(
            annotator=self.annotator,
            output_dir=cache_dir,
            checkpoint_interval=self.checkpoint_interval,
        )

        # Stage 1: Resumable auto annotation.
        processing_report = self.processor.process_dataset(
            dataset_path=source_dir,
            confidence=confidence,
            classes=classes,
            resume=resume,
            progress_callback=progress_callback,
        )

        manifest_path = Path(
            processing_report["manifest_path"]
        )

        records = self._read_manifest(manifest_path)

        successful_images = []
        failed_images = []

        for image_path in images:
            relative_path = self._relative_image_path(
                image_path,
                source_dir,
            )

            record = records.get(relative_path)

            if not record:
                failed_images.append({
                    "image": relative_path,
                    "error": "Annotation result missing from manifest.",
                })
                continue

            if record.get("status") != "success":
                failed_images.append({
                    "image": relative_path,
                    "error": record.get(
                        "error",
                        "Annotation failed.",
                    ),
                })
                continue

            label_path = record.get("label_path")

            if not label_path or not Path(label_path).is_file():
                failed_images.append({
                    "image": relative_path,
                    "error": "Annotation label file missing.",
                })
                continue

            successful_images.append({
                "image_path": image_path,
                "relative_path": relative_path,
                "label_path": Path(label_path),
                "detections": record.get("detections", 0),
            })

        if len(successful_images) < 3:
            raise ValueError(
                "Fewer than 3 successfully annotated images are available. "
                "Check the annotation errors and source dataset."
            )

        # Read detected classes from successful annotation files.
        detected_class_ids = set()

        for item in successful_images:
            with item["label_path"].open(
                "r", encoding="utf-8"
            ) as file:
                for line in file:
                    parts = line.strip().split()

                    if not parts:
                        continue

                    if len(parts) != 5:
                        raise ValueError(
                            f"Invalid annotation format: "
                            f"{item['label_path']}"
                        )

                    detected_class_ids.add(int(parts[0]))

        if not detected_class_ids:
            raise ValueError(
                "No objects were detected in the dataset. "
                "Try another dataset, a compatible pretrained model "
                "or a lower confidence threshold."
            )

        # Stage 2: Class ID remapping.
        original_class_ids = sorted(detected_class_ids)

        class_mapping = {
            original_id: new_id
            for new_id, original_id in enumerate(
                original_class_ids
            )
        }

        model_class_names = getattr(
            self.annotator,
            "class_names",
            {},
        )

        if not isinstance(model_class_names, dict):
            model_class_names = {}

        class_names = [
            str(
                model_class_names.get(
                    class_id,
                    f"class_{class_id}",
                )
            )
            for class_id in original_class_ids
        ]

        # Stage 3: Split successful images.
        split_counts = self._create_split_counts(
            total=len(successful_images),
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        shuffled_images = list(successful_images)

        random_generator = random.Random(self.seed)
        random_generator.shuffle(shuffled_images)

        train_end = split_counts["train"]
        val_end = train_end + split_counts["val"]

        splits = {
            "train": shuffled_images[:train_end],
            "val": shuffled_images[train_end:val_end],
            "test": shuffled_images[val_end:],
        }

        # Only replace generated dataset after annotation has succeeded.
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

        self._create_directories(dataset_dir)

        split_summary = {}

        annotation_summary = {
            "total_source_images": len(images),
            "successfully_annotated_images": len(successful_images),
            "failed_images": len(failed_images),
            "annotated_images": 0,
            "images_without_detections": 0,
            "total_detections": 0,
            "class_distribution": {},
        }

        # Stage 4: Copy images and remapped labels to YOLO folders.
        for split_name, split_images in splits.items():
            copied_count = 0
            split_detections = 0

            for index, item in enumerate(split_images):
                image_path = item["image_path"]

                output_name = (
                    f"{index:06d}_{image_path.stem}"
                    f"{image_path.suffix.lower()}"
                )

                image_output = (
                    dataset_dir
                    / "images"
                    / split_name
                    / output_name
                )

                label_output = (
                    dataset_dir
                    / "labels"
                    / split_name
                    / f"{Path(output_name).stem}.txt"
                )

                shutil.copy2(
                    image_path,
                    image_output,
                )

                rows = self._read_label_rows(
                    item["label_path"],
                    class_mapping,
                )

                self._write_label(
                    label_output,
                    rows,
                )

                split_detections += len(rows)
                copied_count += 1

                if rows:
                    annotation_summary["annotated_images"] += 1
                else:
                    annotation_summary[
                        "images_without_detections"
                    ] += 1

                annotation_summary["total_detections"] += len(rows)

                for row in rows:
                    class_id = int(row.split()[0])
                    class_name = class_names[class_id]

                    distribution = annotation_summary[
                        "class_distribution"
                    ]

                    distribution[class_name] = (
                        distribution.get(class_name, 0) + 1
                    )

            split_summary[split_name] = {
                "images": copied_count,
                "detections": split_detections,
            }

        # Stage 5: Generate YOLO configuration.
        yaml_path = dataset_dir / "data.yaml"

        config = self._write_yaml(
            yaml_path,
            dataset_dir,
            class_names,
        )

        # Stage 6: Dataset report.
        report = {
            "success": True,
            "task": "object_detection",
            "dataset_path": str(source_dir),
            "prepared_dataset": str(dataset_dir),
            "dataset_dir": str(dataset_dir),
            "data_yaml": str(yaml_path),
            "annotation_model": self.model_path,
            "device": self.device,
            "confidence": confidence,
            "total_source_images": len(images),
            "successfully_annotated_images": len(successful_images),
            "failed_images": len(failed_images),
            "failed_image_details": failed_images[:100],
            "total_detections": annotation_summary["total_detections"],
            "annotation_processing": processing_report,
            "annotation_cache": str(cache_dir),
            "class_mapping": {
                str(old_id): {
                    "new_id": new_id,
                    "name": class_names[new_id],
                }
                for old_id, new_id in class_mapping.items()
            },
            "classes": class_names,
            "num_classes": len(class_names),
            "split_summary": split_summary,
            "annotation_summary": annotation_summary,
            "yaml_config": config,
            "review_required": True,
            "warning": (
                "Automatically generated annotations may contain "
                "incorrect or missing objects. Review labels before "
                "training. The pretrained annotation model can only "
                "recognize classes it already knows."
            ),
        }

        report_path = dataset_dir / "dataset_report.json"

        with report_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        self.last_result = report

        return report

    def get_last_result(self):
        return self.last_result
