
from pathlib import Path
from typing import Any
import math


class AnnotationManager:
    """
    Manage YOLO object detection and segmentation annotations.

    Detection format:
        class_id x_center y_center width height

    Segmentation format:
        class_id x1 y1 x2 y2 x3 y3 ...
    
    Coordinates are normalized between 0 and 1.
    """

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
        if not values:
            return False

        return all(
            cls._valid_number(value) and 0 <= value <= 1
            for value in values
        )

    def add_bbox(
        self,
        class_id,
        x_center,
        y_center,
        width,
        height
    ):
        """Add a normalized YOLO bounding box."""

        if not self._valid_class_id(class_id):
            raise ValueError("class_id must be a non-negative integer.")

        coordinates = [x_center, y_center, width, height]

        if not self._validate_coordinates(coordinates):
            raise ValueError("Bounding box coordinates must be between 0 and 1.")

        if width <= 0 or height <= 0:
            raise ValueError("Bounding box width and height must be greater than 0.")

        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            raise ValueError("Bounding box exceeds image boundaries.")

        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            raise ValueError("Bounding box exceeds image boundaries.")

        annotation = {
            "type": "bbox",
            "class_id": class_id,
            "coordinates": [
                float(x_center),
                float(y_center),
                float(width),
                float(height)
            ]
        }

        self.annotations.append(annotation)
        return len(self.annotations) - 1

    def add_polygon(self, class_id, points):
        """Add a normalized segmentation polygon."""

        if not self._valid_class_id(class_id):
            raise ValueError("class_id must be a non-negative integer.")

        if not isinstance(points, (list, tuple)) or len(points) < 3:
            raise ValueError("A polygon must contain at least 3 points.")

        coordinates = []

        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Each polygon point must contain x and y.")

            x, y = point

            if not self._validate_coordinates([x, y]):
                raise ValueError("Polygon coordinates must be between 0 and 1.")

            coordinates.extend([float(x), float(y)])

        annotation = {
            "type": "polygon",
            "class_id": class_id,
            "coordinates": coordinates
        }

        self.annotations.append(annotation)
        return len(self.annotations) - 1

    def get_annotations(self):
        """Return a copy of all annotations."""
        return [item.copy() for item in self.annotations]

    def get_annotation(self, index):
        """Get one annotation by index."""
        if not 0 <= index < len(self.annotations):
            raise IndexError("Annotation index does not exist.")

        return self.annotations[index].copy()

    def update_annotation(self, index, **updates):
        """Update an existing annotation."""

        if not 0 <= index < len(self.annotations):
            raise IndexError("Annotation index does not exist.")

        current = self.annotations[index].copy()

        if "type" in updates:
            current["type"] = updates["type"]

        if "class_id" in updates:
            current["class_id"] = updates["class_id"]

        if "coordinates" in updates:
            current["coordinates"] = updates["coordinates"]

        annotation_type = current["type"]
        class_id = current["class_id"]
        coordinates = current["coordinates"]

        if not self._valid_class_id(class_id):
            raise ValueError("Invalid class_id.")

        if not self._validate_coordinates(coordinates):
            raise ValueError("Invalid annotation coordinates.")

        if annotation_type == "bbox":
            if len(coordinates) != 4:
                raise ValueError("Bounding box must have exactly 4 coordinates.")

            x, y, width, height = coordinates

            if width <= 0 or height <= 0:
                raise ValueError("Bounding box dimensions must be positive.")

            if x - width / 2 < 0 or x + width / 2 > 1:
                raise ValueError("Bounding box exceeds image boundaries.")

            if y - height / 2 < 0 or y + height / 2 > 1:
                raise ValueError("Bounding box exceeds image boundaries.")

        elif annotation_type == "polygon":
            if len(coordinates) < 6 or len(coordinates) % 2 != 0:
                raise ValueError("Polygon requires at least 3 coordinate pairs.")

        else:
            raise ValueError("Annotation type must be bbox or polygon.")

        self.annotations[index] = current
        return current.copy()

    def delete_annotation(self, index):
        """Delete an annotation by index."""

        if not 0 <= index < len(self.annotations):
            raise IndexError("Annotation index does not exist.")

        return self.annotations.pop(index)

    def clear_annotations(self):
        """Remove all annotations."""
        self.annotations.clear()

    def validate_annotations(self, class_count=None):
        """Validate all annotations and return a report."""

        errors = []
        bbox_count = 0
        polygon_count = 0

        for index, annotation in enumerate(self.annotations):
            class_id = annotation.get("class_id")
            annotation_type = annotation.get("type")
            coordinates = annotation.get("coordinates")

            if not self._valid_class_id(class_id):
                errors.append(f"Annotation {index}: invalid class ID.")
                continue

            if class_count is not None:
                if class_id >= class_count:
                    errors.append(
                        f"Annotation {index}: class ID {class_id} "
                        f"exceeds available classes."
                    )

            if not isinstance(coordinates, (list, tuple)):
                errors.append(f"Annotation {index}: coordinates must be a list.")
                continue

            if not self._validate_coordinates(coordinates):
                errors.append(
                    f"Annotation {index}: coordinates must be between 0 and 1."
                )
                continue

            if annotation_type == "bbox":
                if len(coordinates) != 4:
                    errors.append(
                        f"Annotation {index}: bounding box needs 4 coordinates."
                    )
                    continue

                x, y, width, height = coordinates

                if width <= 0 or height <= 0:
                    errors.append(
                        f"Annotation {index}: bounding box dimensions must be positive."
                    )
                    continue

                if (
                    x - width / 2 < 0
                    or x + width / 2 > 1
                    or y - height / 2 < 0
                    or y + height / 2 > 1
                ):
                    errors.append(
                        f"Annotation {index}: bounding box exceeds image boundaries."
                    )
                    continue

                bbox_count += 1

            elif annotation_type == "polygon":
                if len(coordinates) < 6 or len(coordinates) % 2 != 0:
                    errors.append(
                        f"Annotation {index}: invalid polygon coordinates."
                    )
                    continue

                polygon_count += 1

            else:
                errors.append(
                    f"Annotation {index}: unsupported annotation type."
                )

        return {
            "valid": len(errors) == 0,
            "total_annotations": len(self.annotations),
            "bbox_count": bbox_count,
            "polygon_count": polygon_count,
            "errors": errors
        }

    def load_yolo_annotations(self, label_path):
        """Load detection or segmentation annotations from a YOLO TXT file."""

        label_path = Path(label_path)

        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        loaded = []

        with label_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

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

                    class_id = int(class_value)
                    coordinates = [float(value) for value in parts[1:]]

                    if not all(math.isfinite(value) for value in coordinates):
                        raise ValueError("Coordinates must be finite numbers.")

                    if not self._validate_coordinates(coordinates):
                        raise ValueError("Coordinates must be between 0 and 1.")

                    if len(coordinates) == 4:
                        x, y, width, height = coordinates

                        if width <= 0 or height <= 0:
                            raise ValueError("Invalid bounding box dimensions.")

                        if (
                            x - width / 2 < 0
                            or x + width / 2 > 1
                            or y - height / 2 < 0
                            or y + height / 2 > 1
                        ):
                            raise ValueError("Bounding box exceeds image boundaries.")

                        loaded.append({
                            "type": "bbox",
                            "class_id": class_id,
                            "coordinates": coordinates
                        })

                    elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                        loaded.append({
                            "type": "polygon",
                            "class_id": class_id,
                            "coordinates": coordinates
                        })

                    else:
                        raise ValueError("Invalid YOLO annotation format.")

                except (ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"Invalid annotation at line {line_number}: {exc}"
                    ) from exc

        self.annotations = loaded
        return self.get_annotations()

    def save_yolo_annotations(self, label_path, class_count=None):
        """Save annotations in YOLO TXT format."""

        report = self.validate_annotations(class_count=class_count)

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

        label_path.write_text(content, encoding="utf-8")

        return {
            "success": True,
            "path": str(label_path),
            "annotations_saved": len(self.annotations),
            "format": "YOLO"
        }

    def get_summary(self):
        """Get annotation counts and class distribution."""

        class_distribution = {}

        for annotation in self.annotations:
            class_id = annotation["class_id"]
            class_distribution[class_id] = (
                class_distribution.get(class_id, 0) + 1
            )

        return {
            "total_annotations": len(self.annotations),
            "bounding_boxes": sum(
                item["type"] == "bbox" for item in self.annotations
            ),
            "polygons": sum(
                item["type"] == "polygon" for item in self.annotations
            ),
            "class_distribution": class_distribution
        }
