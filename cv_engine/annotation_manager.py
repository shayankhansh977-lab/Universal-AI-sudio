
from pathlib import Path
from copy import deepcopy
import math
import os


class AnnotationManager:
    """Manage and validate YOLO detection and segmentation annotations."""

    def __init__(self, class_names=None):
        self.class_names = list(class_names or [])
        self.annotations = []

    @staticmethod
    def _valid_class_id(class_id):
        return (
            isinstance(class_id, int)
            and not isinstance(class_id, bool)
            and class_id >= 0
        )

    @staticmethod
    def _valid_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    @classmethod
    def _validate_coordinates(cls, values):
        return (
            isinstance(values, (list, tuple))
            and len(values) > 0
            and all(
                cls._valid_number(value) and 0 <= value <= 1
                for value in values
            )
        )

    @staticmethod
    def _validate_bbox(coordinates):
        if len(coordinates) != 4:
            raise ValueError("Bounding box requires exactly 4 coordinates.")

        x, y, width, height = coordinates

        if width <= 0 or height <= 0:
            raise ValueError("Bounding box dimensions must be positive.")

        if (
            x - width / 2 < 0
            or x + width / 2 > 1
            or y - height / 2 < 0
            or y + height / 2 > 1
        ):
            raise ValueError("Bounding box exceeds image boundaries.")

    @classmethod
    def _validate_annotation(cls, annotation, class_count=None):
        if not isinstance(annotation, dict):
            raise ValueError("Annotation must be a dictionary.")

        class_id = annotation.get("class_id")
        annotation_type = annotation.get("type")
        coordinates = annotation.get("coordinates")

        if not cls._valid_class_id(class_id):
            raise ValueError("Invalid class ID.")

        if class_count is not None:
            if class_id >= class_count:
                raise ValueError("Class ID exceeds available classes.")

        if not cls._validate_coordinates(coordinates):
            raise ValueError("Invalid normalized coordinates.")

        if annotation_type == "bbox":
            cls._validate_bbox(coordinates)

        elif annotation_type == "polygon":
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise ValueError("Polygon requires at least 3 coordinate pairs.")

        else:
            raise ValueError("Annotation type must be bbox or polygon.")

        return True

    def add_bbox(self, class_id, x_center, y_center, width, height):
        annotation = {
            "type": "bbox",
            "class_id": class_id,
            "coordinates": [
                x_center, y_center, width, height
            ]
        }

        self._validate_annotation(annotation)
        self.annotations.append(annotation)

        return len(self.annotations) - 1

    def add_polygon(self, class_id, points):
        if not isinstance(points, (list, tuple)):
            raise ValueError("Points must be a list or tuple.")

        coordinates = []

        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Each point must contain x and y.")

            coordinates.extend(point)

        annotation = {
            "type": "polygon",
            "class_id": class_id,
            "coordinates": coordinates
        }

        self._validate_annotation(annotation)
        self.annotations.append(annotation)

        return len(self.annotations) - 1

    def get_annotations(self):
        return deepcopy(self.annotations)

    def get_annotation(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise IndexError("Invalid annotation index.")

        try:
            return deepcopy(self.annotations[index])
        except IndexError:
            raise IndexError("Annotation index does not exist.")

    def update_annotation(self, index, **updates):
        current = self.get_annotation(index)

        allowed = {"type", "class_id", "coordinates"}

        if not set(updates).issubset(allowed):
            raise ValueError("Unsupported annotation update field.")

        current.update(deepcopy(updates))
        self._validate_annotation(current)

        self.annotations[index] = current
        return deepcopy(current)

    def delete_annotation(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise IndexError("Invalid annotation index.")

        try:
            return self.annotations.pop(index)
        except IndexError:
            raise IndexError("Annotation index does not exist.")

    def clear_annotations(self):
        self.annotations.clear()

    def validate_annotations(self, class_count=None):
        errors = []
        bbox_count = 0
        polygon_count = 0

        for index, annotation in enumerate(self.annotations):
            try:
                self._validate_annotation(annotation, class_count)

                if annotation["type"] == "bbox":
                    bbox_count += 1
                else:
                    polygon_count += 1

            except (ValueError, TypeError, KeyError) as exc:
                errors.append(f"Annotation {index}: {exc}")

        return {
            "valid": not errors,
            "total_annotations": len(self.annotations),
            "bbox_count": bbox_count,
            "polygon_count": polygon_count,
            "errors": errors
        }

    def load_yolo_annotations(self, label_path):
        label_path = Path(label_path)

        if not label_path.is_file():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        loaded = []

        with label_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                parts = line.strip().split()

                if not parts:
                    continue

                try:
                    if len(parts) < 5:
                        raise ValueError("Not enough values.")

                    class_value = float(parts[0])

                    if (
                        not math.isfinite(class_value)
                        or not class_value.is_integer()
                        or class_value < 0
                    ):
                        raise ValueError("Invalid class ID.")

                    annotation = {
                        "class_id": int(class_value),
                        "coordinates": [float(v) for v in parts[1:]]
                    }

                    annotation["type"] = (
                        "bbox" if len(parts) == 5 else "polygon"
                    )

                    self._validate_annotation(annotation)
                    loaded.append(annotation)

                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(
                        f"Invalid annotation at line {line_number}: {exc}"
                    ) from exc

        self.annotations = loaded
        return self.get_annotations()

    def save_yolo_annotations(self, label_path, class_count=None):
        report = self.validate_annotations(class_count)

        if not report["valid"]:
            raise ValueError(
                "Cannot save invalid annotations: "
                + "; ".join(report["errors"])
            )

        label_path = Path(label_path)
        label_path.parent.mkdir(parents=True, exist_ok=True)

        lines = []

        for annotation in self.annotations:
            values = [str(annotation["class_id"])]

            values.extend(
                f"{value:.8f}".rstrip("0").rstrip(".")
                for value in annotation["coordinates"]
            )

            lines.append(" ".join(values))

        content = "\n".join(lines)
        if content:
            content += "\n"

        temporary_path = label_path.with_name(
            label_path.name + ".tmp"
        )

        try:
            temporary_path.write_text(content, encoding="utf-8")
            os.replace(temporary_path, label_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return {
            "success": True,
            "path": str(label_path),
            "annotations_saved": len(self.annotations),
            "format": "YOLO"
        }

    def get_summary(self):
        distribution = {}

        for annotation in self.annotations:
            class_id = annotation["class_id"]
            distribution[class_id] = distribution.get(class_id, 0) + 1

        return {
            "total_annotations": len(self.annotations),
            "bounding_boxes": sum(
                item["type"] == "bbox" for item in self.annotations
            ),
            "polygons": sum(
                item["type"] == "polygon" for item in self.annotations
            ),
            "class_distribution": distribution
        }
