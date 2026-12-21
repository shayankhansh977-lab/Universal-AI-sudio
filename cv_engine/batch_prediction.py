
from pathlib import Path
from typing import Any, Optional
import csv
import json

from cv_engine.prediction_engine import CVPredictionEngine


class CVBatchPredictionEngine:
    """
    Memory-efficient batch inference for image classification,
    object detection, segmentation and tracking models.

    Images are processed one at a time. batch_size controls
    progress grouping; it does not load an entire batch into RAM.
    """

    IMAGE_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }

    def __init__(
        self,
        prediction_engine: CVPredictionEngine,
        output_dir: str | Path = "outputs/cv_batch_predictions",
        batch_size: int = 16,
    ):
        if prediction_engine is None:
            raise ValueError("A prediction engine is required.")

        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.prediction_engine = prediction_engine
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.last_result = None

    @staticmethod
    def _validate_confidence(value, name="confidence"):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be a number between 0 and 1.")

    @staticmethod
    def _validate_image_size(image_size):
        if (
            not isinstance(image_size, int)
            or isinstance(image_size, bool)
            or image_size <= 0
        ):
            raise ValueError("image_size must be a positive integer.")

    @staticmethod
    def _validate_top_k(top_k):
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

    @classmethod
    def _is_image(cls, path: Path):
        return path.is_file() and path.suffix.lower() in cls.IMAGE_EXTENSIONS

    @classmethod
    def _collect_images(cls, images):
        """Normalize and validate a collection of image paths."""

        if isinstance(images, (str, Path)):
            images = [images]

        if not isinstance(images, (list, tuple, set)):
            raise TypeError("images must be a path or a collection of paths.")

        collected = []
        seen = set()

        for item in images:
            path = Path(item).expanduser()

            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")

            if not path.is_file():
                raise ValueError(f"Expected an image file, got: {path}")

            if not cls._is_image(path):
                raise ValueError(f"Unsupported image format: {path}")

            resolved = str(path.resolve())

            if resolved not in seen:
                seen.add(resolved)
                collected.append(path)

        if not collected:
            raise ValueError("No supported images were provided.")

        return collected

    @classmethod
    def _collect_folder(cls, folder, recursive=True):
        """Find supported images in a folder."""

        folder = Path(folder).expanduser()

        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")

        if not folder.is_dir():
            raise NotADirectoryError(f"Expected a folder: {folder}")

        iterator = folder.rglob("*") if recursive else folder.iterdir()

        images = sorted(
            (path for path in iterator if cls._is_image(path)),
            key=lambda path: str(path).lower(),
        )

        if not images:
            raise ValueError(
                f"No supported images found in folder: {folder}"
            )

        return images

    def _prediction_output_path(self, index, image_path):
        """Generate unique annotated-image output paths."""

        filename = f"{index:06d}_{image_path.stem}_predicted.jpg"
        return self.output_dir / "annotated" / filename

    def _predict_one(
        self,
        image_path,
        index,
        confidence,
        image_size,
        min_confidence,
        top_k,
        save_annotated,
        model,
        class_names,
    ):
        engine = self.prediction_engine
        task = engine.task

        if task in engine.DETECTION_TASKS:
            output_path = (
                self._prediction_output_path(index, image_path)
                if save_annotated
                else None
            )

            result = engine.predict_image(
                image=image_path,
                confidence=confidence,
                image_size=image_size,
                output_path=output_path,
            )

            result["confidence_threshold"] = confidence
            result["confidence_passed"] = True

        elif task in {"classification", "image_classification"}:
            result = engine.predict_classification(
                image=image_path,
                model=model,
                image_size=image_size,
                class_names=class_names,
                top_k=top_k,
            )

            predicted_confidence = float(result["confidence"])

            result["confidence_threshold"] = min_confidence
            result["confidence_passed"] = (
                predicted_confidence >= min_confidence
            )

            result["below_confidence_threshold"] = (
                not result["confidence_passed"]
            )

        else:
            raise ValueError(
                f"Batch image prediction does not support task: {task}"
            )

        result["image_path"] = str(image_path)
        result["filename"] = image_path.name
        result["index"] = index
        result["status"] = (
            "completed"
            if result.get("confidence_passed", True)
            else "low_confidence"
        )

        return result

    @staticmethod
    def _json_safe(value):
        """Convert common NumPy values into JSON-compatible values."""

        if hasattr(value, "tolist"):
            return value.tolist()

        if hasattr(value, "item"):
            return value.item()

        if isinstance(value, Path):
            return str(value)

        raise TypeError(f"Cannot serialize value of type {type(value).__name__}")

    def _write_reports(self, results):
        """Save detailed JSON and flattened CSV reports."""

        report_dir = self.output_dir / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)

        json_path = report_dir / "batch_predictions.json"
        csv_path = report_dir / "batch_predictions.csv"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False,
                default=self._json_safe,
            )

        fieldnames = [
            "index",
            "filename",
            "image_path",
            "status",
            "success",
            "task",
            "predicted_class",
            "confidence",
            "confidence_threshold",
            "confidence_passed",
            "detections_count",
            "detections",
            "annotated_image_path",
            "error",
        ]

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()

            for result in results:
                row = dict(result)

                if "detections" in row:
                    row["detections"] = json.dumps(
                        row["detections"],
                        ensure_ascii=False,
                    )

                writer.writerow(row)

        return {
            "json_report": str(json_path),
            "csv_report": str(csv_path),
        }

    def predict_images(
        self,
        images,
        confidence=0.25,
        image_size=640,
        min_confidence=0.0,
        top_k=5,
        save_annotated=True,
        model: Any = None,
        class_names: Optional[list] = None,
    ):
        """
        Predict multiple image paths.

        Detection uses confidence as the model threshold.
        Classification uses min_confidence to flag low-confidence
        predictions without silently discarding their results.
        """

        self._validate_confidence(confidence, "confidence")
        self._validate_confidence(min_confidence, "min_confidence")
        self._validate_image_size(image_size)
        self._validate_top_k(top_k)

        if not isinstance(save_annotated, bool):
            raise ValueError("save_annotated must be True or False.")

        image_paths = self._collect_images(images)

        results = []
        successful = 0
        failed = 0
        low_confidence = 0

        total = len(image_paths)

        # Process sequentially to keep memory usage predictable.
        # batch_size groups progress without loading images together.
        for batch_start in range(0, total, self.batch_size):
            batch = image_paths[
                batch_start:batch_start + self.batch_size
            ]

            for offset, image_path in enumerate(batch):
                index = batch_start + offset + 1

                try:
                    result = self._predict_one(
                        image_path=image_path,
                        index=index,
                        confidence=confidence,
                        image_size=image_size,
                        min_confidence=min_confidence,
                        top_k=top_k,
                        save_annotated=save_annotated,
                        model=model,
                        class_names=class_names,
                    )

                    results.append(result)
                    successful += 1

                    if result["status"] == "low_confidence":
                        low_confidence += 1

                except Exception as error:
                    failed += 1

                    results.append({
                        "index": index,
                        "image_path": str(image_path),
                        "filename": image_path.name,
                        "success": False,
                        "status": "failed",
                        "error": str(error),
                    })

        report_paths = self._write_reports(results)

        summary = {
            "total_images": total,
            "processed": successful,
            "failed": failed,
            "low_confidence": low_confidence,
            "batch_size": self.batch_size,
            "batches_processed": (
                total + self.batch_size - 1
            ) // self.batch_size,
        }

        final_result = {
            "success": successful > 0,
            "task": self.prediction_engine.task,
            "summary": summary,
            "results": results,
            "reports": report_paths,
            "output_dir": str(self.output_dir),
        }

        self.last_result = final_result
        return final_result

    def predict_folder(
        self,
        folder,
        recursive=True,
        confidence=0.25,
        image_size=640,
        min_confidence=0.0,
        top_k=5,
        save_annotated=True,
        model: Any = None,
        class_names: Optional[list] = None,
    ):
        """Predict all supported images in a folder."""

        image_paths = self._collect_folder(
            folder,
            recursive=recursive,
        )

        return self.predict_images(
            images=image_paths,
            confidence=confidence,
            image_size=image_size,
            min_confidence=min_confidence,
            top_k=top_k,
            save_annotated=save_annotated,
            model=model,
            class_names=class_names,
        )

    def get_last_result(self):
        """Return the most recent batch prediction result."""
        return self.last_result
