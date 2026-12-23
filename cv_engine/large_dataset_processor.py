
import os
import json
import hashlib
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Callable


class LargeDatasetProcessor:
    """
    Memory-efficient, resumable image auto-annotation processor.

    Features:
    - Processes images one at a time.
    - Saves YOLO labels directly to disk.
    - Stores progress in a JSON checkpoint.
    - Stores per-image results in a JSONL manifest.
    - Resumes only unchanged images with matching settings.
    - Detects modified or replaced source images.
    - Retries failed images on the next run.
    - Continues after individual image errors.
    """

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".webp", ".tif", ".tiff"
    }

    def __init__(
        self,
        annotator,
        output_dir="outputs/cv_large_dataset",
        checkpoint_interval=25,
    ):
        if annotator is None:
            raise ValueError("An AutoAnnotator instance is required.")

        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1.")

        self.annotator = annotator
        self.output_dir = Path(output_dir).resolve()
        self.labels_dir = self.output_dir / "labels"
        self.checkpoint_path = self.output_dir / "checkpoint.json"
        self.manifest_path = self.output_dir / "manifest.jsonl"

        self.checkpoint_interval = int(checkpoint_interval)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _timestamp():
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _atomic_json_write(path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fd, temporary_path = tempfile.mkstemp(
            prefix=path.name,
            suffix=".tmp",
            dir=str(path.parent),
        )

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(data, file, indent=2, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, path)

        except Exception:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
            raise

    @staticmethod
    def _file_sha256(file_path, chunk_size=1024 * 1024):
        """Calculate a file's SHA-256 without loading it all into memory."""
        digest = hashlib.sha256()

        with Path(file_path).open("rb") as file:
            while True:
                chunk = file.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)

        return digest.hexdigest()

    @staticmethod
    def _processing_signature(confidence, classes, model_path):
        """
        Create a signature for settings that affect annotations.
        """
        model_info = str(model_path or "unknown")

        try:
            model_file = Path(model_info)

            if model_file.is_file():
                model_info = {
                    "path": str(model_file.resolve()),
                    "sha256": LargeDatasetProcessor._file_sha256(
                        model_file
                    ),
                }
        except (OSError, ValueError):
            pass

        settings = {
            "confidence": float(confidence),
            "classes": (
                sorted(set(int(item) for item in classes))
                if classes is not None
                else None
            ),
            "model": model_info,
        }

        encoded = json.dumps(
            settings,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    def _scan_images(self, dataset_path):
        dataset_path = Path(dataset_path).resolve()

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {dataset_path}"
            )

        if not dataset_path.is_dir():
            raise NotADirectoryError(
                f"Dataset path is not a directory: {dataset_path}"
            )

        images = []

        for path in dataset_path.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in self.IMAGE_EXTENSIONS:
                continue

            resolved = path.resolve()

            try:
                resolved.relative_to(self.output_dir)
                continue
            except ValueError:
                pass

            images.append(path)

        return sorted(images, key=lambda p: str(p).lower())

    @staticmethod
    def _relative_path(image_path, dataset_path):
        return image_path.relative_to(dataset_path).as_posix()

    @staticmethod
    def _make_label_filename(relative_path):
        digest = hashlib.sha256(
            relative_path.encode("utf-8")
        ).hexdigest()[:16]

        original_name = Path(relative_path).stem
        safe_name = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in original_name
        )[:60]

        return f"{safe_name}_{digest}.txt"

    def _load_completed_images(self):
        """
        Read JSONL incrementally and remember the latest record
        for each relative image path.
        """
        completed = {}

        if not self.manifest_path.exists():
            return completed

        with self.manifest_path.open(
            "r", encoding="utf-8"
        ) as file:
            for line in file:
                try:
                    record = json.loads(line)
                    relative_path = record.get("image")

                    if relative_path:
                        completed[relative_path] = record

                except (json.JSONDecodeError, TypeError):
                    continue

        return completed

    def _append_manifest(self, record):
        with self.manifest_path.open(
            "a", encoding="utf-8"
        ) as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())

    @staticmethod
    def _validate_detections(detections):
        rows = []
        invalid_count = 0

        for detection in detections:
            try:
                class_id = int(detection["class_id"])
                bbox = detection["bbox"]

                x = float(bbox["x_center"])
                y = float(bbox["y_center"])
                width = float(bbox["width"])
                height = float(bbox["height"])

                if class_id < 0:
                    raise ValueError("Negative class ID.")

                if not all(
                    0.0 <= value <= 1.0
                    for value in (x, y, width, height)
                ):
                    raise ValueError(
                        "Coordinates outside normalized range."
                    )

                if width <= 0 or height <= 0:
                    raise ValueError(
                        "Invalid bounding box dimensions."
                    )

                rows.append(
                    f"{class_id} {x:.8f} {y:.8f} "
                    f"{width:.8f} {height:.8f}"
                )

            except (KeyError, TypeError, ValueError, OverflowError):
                invalid_count += 1

        return rows, invalid_count

    def _save_label(self, relative_path, detections):
        filename = self._make_label_filename(relative_path)
        label_path = self.labels_dir / filename

        rows, invalid_count = self._validate_detections(detections)

        fd, temporary_path = tempfile.mkstemp(
            prefix=filename,
            suffix=".tmp",
            dir=str(self.labels_dir),
        )

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                if rows:
                    file.write("\n".join(rows) + "\n")

                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, label_path)

        except Exception:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
            raise

        return label_path, len(rows), invalid_count

    def _save_checkpoint(self, stats, total, current_image):
        checkpoint = {
            "status": "processing",
            "total_images": total,
            "processed_images": stats["processed"],
            "successful_images": stats["successful"],
            "failed_images": stats["failed"],
            "skipped_images": stats["skipped"],
            "images_with_detections": stats["with_detections"],
            "total_detections": stats["detections"],
            "current_image": current_image,
            "updated_at": self._timestamp(),
        }

        self._atomic_json_write(self.checkpoint_path, checkpoint)

    def process_dataset(
        self,
        dataset_path,
        confidence=0.25,
        classes=None,
        resume=True,
        progress_callback: Optional[Callable] = None,
        max_images=None,
    ):
        """
        Process an image dataset.

        Previously successful images are skipped only if:
        - The image content is unchanged.
        - Annotation settings match.
        - The previous label file still exists.

        Failed or changed images are processed again.
        """

        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        if classes is not None:
            if not isinstance(classes, (list, tuple, set)):
                raise ValueError(
                    "classes must be a list, tuple, set or None."
                )

            try:
                classes = sorted(set(int(item) for item in classes))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    "classes must contain valid integer class IDs."
                ) from error

            if any(item < 0 for item in classes):
                raise ValueError("Class IDs cannot be negative.")

        dataset_path = Path(dataset_path).resolve()
        images = self._scan_images(dataset_path)

        if max_images is not None:
            max_images = int(max_images)

            if max_images < 1:
                raise ValueError("max_images must be positive.")

            images = images[:max_images]

        total = len(images)

        if total == 0:
            raise ValueError(
                "No supported images found in the dataset."
            )

        model_path = getattr(
            self.annotator,
            "model_path",
            "unknown",
        )

        processing_signature = self._processing_signature(
            confidence,
            classes,
            model_path,
        )

        previous_records = (
            self._load_completed_images() if resume else {}
        )

        if not resume:
            self.manifest_path.write_text(
                "",
                encoding="utf-8",
            )
            previous_records = {}

        stats = {
            "processed": 0,
            "successful": 0,
            "failed": 0,
            "skipped": 0,
            "with_detections": 0,
            "detections": 0,
            "invalid_detections": 0,
        }

        run_started = self._timestamp()

        for index, image_path in enumerate(images, start=1):
            relative_path = self._relative_path(
                image_path,
                dataset_path,
            )

            current_status = "error"

            try:
                image_fingerprint = self._file_sha256(image_path)

                previous = previous_records.get(relative_path)

                can_skip = (
                    resume
                    and previous is not None
                    and previous.get("status") == "success"
                    and previous.get("image_sha256") == image_fingerprint
                    and previous.get("processing_signature")
                    == processing_signature
                    and previous.get("label_path")
                    and Path(previous["label_path"]).is_file()
                )

                if can_skip:
                    stats["skipped"] += 1
                    stats["processed"] += 1

                    current_status = "skipped"

                else:
                    result = self.annotator.annotate_image(
                        image_path=str(image_path),
                        confidence=confidence,
                        classes=classes,
                    )

                    if not isinstance(result, dict):
                        raise ValueError(
                            "Annotator returned an invalid result."
                        )

                    if result.get("success") is False:
                        raise RuntimeError(
                            result.get(
                                "error",
                                "Annotation failed.",
                            )
                        )

                    detections = result.get("detections", [])

                    if not isinstance(detections, list):
                        raise ValueError(
                            "Annotator detections must be a list."
                        )

                    label_path, detection_count, invalid_count = (
                        self._save_label(
                            relative_path,
                            detections,
                        )
                    )

                    record = {
                        "image": relative_path,
                        "status": "success",
                        "label_path": str(label_path),
                        "detections": detection_count,
                        "invalid_detections": invalid_count,
                        "image_sha256": image_fingerprint,
                        "processing_signature": processing_signature,
                        "processed_at": self._timestamp(),
                    }

                    self._append_manifest(record)

                    stats["successful"] += 1
                    stats["processed"] += 1
                    stats["detections"] += detection_count
                    stats["invalid_detections"] += invalid_count

                    if detection_count > 0:
                        stats["with_detections"] += 1

                    current_status = "success"

            except Exception as error:
                record = {
                    "image": relative_path,
                    "status": "error",
                    "error": str(error),
                    "processing_signature": processing_signature,
                    "processed_at": self._timestamp(),
                }

                self._append_manifest(record)

                stats["failed"] += 1
                stats["processed"] += 1
                current_status = "error"

            if (
                stats["processed"] % self.checkpoint_interval == 0
                or index == total
            ):
                self._save_checkpoint(
                    stats,
                    total,
                    relative_path,
                )

            if progress_callback:
                progress_callback({
                    **stats,
                    "total": total,
                    "current": index,
                    "image": relative_path,
                    "status": current_status,
                    "percentage": round(
                        (index / total) * 100,
                        2,
                    ),
                })

        final_report = {
            "status": "completed",
            "dataset_path": str(dataset_path),
            "output_dir": str(self.output_dir),
            "labels_dir": str(self.labels_dir),
            "manifest_path": str(self.manifest_path),
            "total_images": total,
            **stats,
            "confidence": confidence,
            "classes": classes,
            "processing_signature": processing_signature,
            "resumed": bool(resume and previous_records),
            "started_at": run_started,
            "completed_at": self._timestamp(),
        }

        self._atomic_json_write(
            self.output_dir / "processing_report.json",
            final_report,
        )

        self._atomic_json_write(
            self.checkpoint_path,
            {
                **final_report,
                "status": "completed",
            },
        )

        return final_report
