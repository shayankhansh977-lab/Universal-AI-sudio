
from pathlib import Path

from cv_engine.annotation_manager import AnnotationManager


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


class AutoAnnotator:
    """
    Automatically generate YOLO annotations using a pretrained
    Ultralytics YOLO model.

    Supports:
        - Single image annotation
        - Complete image folder annotation
        - Confidence filtering
        - YOLO detection TXT export
        - CPU inference by default

    Note:
        This module generates object detection bounding boxes.
        It does not generate segmentation polygons.
    """

    def __init__(self, model_path="yolo11n.pt", device="cpu"):
        self.model_path = str(model_path)
        self.device = device
        self.model = None
        self.class_names = {}

    @staticmethod
    def _get_image_files(dataset_path):
        """Find supported images inside a folder."""

        dataset_path = Path(dataset_path)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset path does not exist: {dataset_path}"
            )

        if not dataset_path.is_dir():
            raise NotADirectoryError(
                f"Expected an image directory: {dataset_path}"
            )

        return sorted(
            path for path in dataset_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def load_model(self):
        """Load the pretrained Ultralytics YOLO model."""

        if self.model is not None:
            return self.model

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for auto annotation. "
                "Install it using: pip install ultralytics"
            ) from exc

        self.model = YOLO(self.model_path)

        names = getattr(self.model, "names", {})

        if isinstance(names, dict):
            self.class_names = dict(names)
        elif isinstance(names, (list, tuple)):
            self.class_names = {
                index: name for index, name in enumerate(names)
            }
        else:
            self.class_names = {}

        return self.model

    @staticmethod
    def _to_list(values):
        """Convert tensors, arrays or ordinary values into a list."""

        if hasattr(values, "detach"):
            values = values.detach()

        if hasattr(values, "cpu"):
            values = values.cpu()

        if hasattr(values, "tolist"):
            values = values.tolist()

        return values

    def _extract_detections(self, result):
        """Extract normalized YOLO bounding boxes from one result."""

        boxes = getattr(result, "boxes", None)

        if boxes is None:
            return []

        xywhn = getattr(boxes, "xywhn", None)
        classes = getattr(boxes, "cls", None)
        confidences = getattr(boxes, "conf", None)

        if xywhn is None or classes is None:
            return []

        xywhn = self._to_list(xywhn)
        classes = self._to_list(classes)

        if confidences is None:
            confidences = [0.0] * len(classes)
        else:
            confidences = self._to_list(confidences)

        if len(xywhn) != len(classes) or len(classes) != len(confidences):
            raise ValueError("Model returned inconsistent detection data.")

        detections = []

        for coordinates, class_value, confidence in zip(
            xywhn, classes, confidences
        ):
            if len(coordinates) != 4:
                raise ValueError("Model returned an invalid bounding box.")

            class_id_value = float(class_value)

            if (
                not class_id_value.is_integer()
                or class_id_value < 0
            ):
                raise ValueError("Model returned an invalid class ID.")

            class_id = int(class_id_value)
            confidence = float(confidence)

            if not 0 <= confidence <= 1:
                raise ValueError("Model returned an invalid confidence score.")

            x_center, y_center, width, height = [
                float(value) for value in coordinates
            ]

            detections.append({
                "class_id": class_id,
                "class_name": self.class_names.get(
                    class_id, f"class_{class_id}"
                ),
                "confidence": confidence,
                "bbox": {
                    "x_center": x_center,
                    "y_center": y_center,
                    "width": width,
                    "height": height
                }
            })

        return detections

    def annotate_image(
        self,
        image_path,
        output_dir=None,
        confidence=0.25,
        classes=None
    ):
        """
        Detect objects in one image and optionally save YOLO labels.

        Returns detections, annotation statistics and label file path.
        """

        image_path = Path(image_path)

        if not image_path.exists() or not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Unsupported image format.")

        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 < confidence <= 1
        ):
            raise ValueError("Confidence must be greater than 0 and at most 1.")

        if classes is not None:
            if not isinstance(classes, (list, tuple)):
                raise ValueError("classes must be a list or tuple.")

            if any(
                isinstance(class_id, bool)
                or not isinstance(class_id, int)
                or class_id < 0
                for class_id in classes
            ):
                raise ValueError("Class IDs must be non-negative integers.")

        model = self.load_model()

        results = model.predict(
            source=str(image_path),
            conf=float(confidence),
            classes=list(classes) if classes is not None else None,
            device=self.device,
            verbose=False
        )

        if results is None:
            results = []

        if not isinstance(results, (list, tuple)):
            results = list(results)

        if len(results) == 0:
            detections = []
        else:
            detections = self._extract_detections(results[0])

        manager = AnnotationManager()

        for detection in detections:
            bbox = detection["bbox"]

            manager.add_bbox(
                class_id=detection["class_id"],
                x_center=bbox["x_center"],
                y_center=bbox["y_center"],
                width=bbox["width"],
                height=bbox["height"]
            )

        label_path = None

        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            label_path = output_dir / f"{image_path.stem}.txt"

            manager.save_yolo_annotations(label_path)

        return {
            "success": True,
            "image": str(image_path),
            "total_detections": len(detections),
            "detections": detections,
            "annotation_summary": manager.get_summary(),
            "label_path": str(label_path) if label_path else None
        }

    def annotate_dataset(
        self,
        dataset_path,
        output_dir,
        confidence=0.25,
        classes=None
    ):
        """
        Automatically annotate every supported image in a dataset.

        Output labels preserve the image folder structure to avoid
        filename collisions.
        """

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir)

        image_files = self._get_image_files(dataset_path)

        if not image_files:
            raise ValueError("No supported images found in the dataset.")

        results = []
        errors = []
        total_detections = 0

        for image_path in image_files:
            relative_path = image_path.relative_to(dataset_path)

            label_path = (
                output_dir
                / relative_path.parent
                / f"{image_path.stem}.txt"
            )

            try:
                result = self.annotate_image(
                    image_path=image_path,
                    output_dir=label_path.parent,
                    confidence=confidence,
                    classes=classes
                )

                # Rename the generated label if the image extension
                # or folder layout produces the same TXT filename.
                generated_path = Path(result["label_path"])

                if generated_path != label_path:
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    generated_path.replace(label_path)

                result["label_path"] = str(label_path)

                results.append(result)
                total_detections += result["total_detections"]

            except Exception as exc:
                errors.append({
                    "image": str(image_path),
                    "error": str(exc)
                })

        return {
            "success": len(errors) == 0,
            "dataset": str(dataset_path),
            "output_dir": str(output_dir),
            "total_images": len(image_files),
            "processed_images": len(results),
            "failed_images": len(errors),
            "total_detections": total_detections,
            "results": results,
            "errors": errors
        }
