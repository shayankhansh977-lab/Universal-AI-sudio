

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


class CVAugmentor:

    DEFAULT_OPERATIONS = [
        "horizontal_flip",
        "vertical_flip",
        "rotate_90",
        "rotate_180",
        "rotate_270",
        "brightness",
        "contrast",
        "color",
        "blur",
        "noise",
    ]

    def __init__(self, seed=None):
        self.random = random.Random(seed)

    @staticmethod
    def validate_operations(operations):
        if not isinstance(operations, (list, tuple)):
            raise ValueError("Operations must be a list or tuple.")

        invalid = set(operations) - set(CVAugmentor.DEFAULT_OPERATIONS)

        if invalid:
            raise ValueError(
                f"Unsupported augmentation operations: {sorted(invalid)}"
            )

        return True

    def _apply_operation(self, image, operation):

        if operation == "horizontal_flip":
            return ImageOps.mirror(image)

        if operation == "vertical_flip":
            return ImageOps.flip(image)

        if operation == "rotate_90":
            return image.transpose(Image.Transpose.ROTATE_90)

        if operation == "rotate_180":
            return image.transpose(Image.Transpose.ROTATE_180)

        if operation == "rotate_270":
            return image.transpose(Image.Transpose.ROTATE_270)

        if operation == "brightness":
            return ImageEnhance.Brightness(image).enhance(
                self.random.uniform(0.7, 1.3)
            )

        if operation == "contrast":
            return ImageEnhance.Contrast(image).enhance(
                self.random.uniform(0.7, 1.3)
            )

        if operation == "color":
            return ImageEnhance.Color(image).enhance(
                self.random.uniform(0.7, 1.3)
            )

        if operation == "blur":
            return image.filter(
                ImageFilter.GaussianBlur(
                    self.random.uniform(0.5, 1.5)
                )
            )

        if operation == "noise":
            array = np.asarray(image).astype(np.float32)

            rng = np.random.default_rng(
                self.random.randint(0, 2**32 - 1)
            )

            noise = rng.normal(0, 8, array.shape)

            array = np.clip(
                array + noise, 0, 255
            ).astype(np.uint8)

            return Image.fromarray(array)

        raise ValueError(f"Unknown operation: {operation}")

    def augment_image(
        self,
        image_path,
        output_path=None,
        operations=None
    ):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError("Unsupported image format.")

        operations = list(
            operations if operations is not None
            else self.DEFAULT_OPERATIONS
        )

        self.validate_operations(operations)

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        original_size = image.size

        for operation in operations:
            image = self._apply_operation(image, operation)

        if output_path is None:
            return image

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        image.save(output_path)

        return {
            "output_path": str(output_path),
            "original_size": original_size,
            "output_size": image.size,
            "operations": operations,
        }

    @staticmethod
    def transform_yolo_label(label_text, operations):

        geometric_operations = {
            "horizontal_flip",
            "vertical_flip",
            "rotate_90",
            "rotate_180",
            "rotate_270",
        }

        lines = []

        for line in label_text.splitlines():

            if not line.strip():
                continue

            values = line.split()

            try:
                class_id = values[0]
                coordinates = [
                    float(value) for value in values[1:]
                ]
            except (ValueError, IndexError):
                raise ValueError("Invalid YOLO label format.")

            if len(coordinates) == 4:

                x, y, width, height = coordinates

                if not (
                    0 <= x <= 1 and
                    0 <= y <= 1 and
                    0 <= width <= 1 and
                    0 <= height <= 1
                ):
                    raise ValueError(
                        "YOLO coordinates must be normalized."
                    )

                for operation in operations:

                    if operation not in geometric_operations:
                        continue

                    if operation == "horizontal_flip":
                        x = 1 - x

                    elif operation == "vertical_flip":
                        y = 1 - y

                    elif operation == "rotate_90":
                        x, y = 1 - y, x
                        width, height = height, width

                    elif operation == "rotate_180":
                        x, y = 1 - x, 1 - y

                    elif operation == "rotate_270":
                        x, y = y, 1 - x
                        width, height = height, width

                coordinates = [x, y, width, height]

            elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:

                points = list(zip(
                    coordinates[::2],
                    coordinates[1::2]
                ))

                if any(
                    not (0 <= x <= 1 and 0 <= y <= 1)
                    for x, y in points
                ):
                    raise ValueError(
                        "Segmentation coordinates must be normalized."
                    )

                for operation in operations:

                    if operation not in geometric_operations:
                        continue

                    transformed = []

                    for x, y in points:

                        if operation == "horizontal_flip":
                            x = 1 - x

                        elif operation == "vertical_flip":
                            y = 1 - y

                        elif operation == "rotate_90":
                            x, y = 1 - y, x

                        elif operation == "rotate_180":
                            x, y = 1 - x, 1 - y

                        elif operation == "rotate_270":
                            x, y = y, 1 - x

                        transformed.append((x, y))

                    points = transformed

                coordinates = [
                    value
                    for point in points
                    for value in point
                ]

            else:
                raise ValueError(
                    "YOLO label must contain 4 bbox values "
                    "or an even number of polygon coordinates."
                )

            formatted = [class_id] + [
                f"{value:.8f}" for value in coordinates
            ]

            lines.append(" ".join(formatted))

        return "\n".join(lines)

    @staticmethod
    def _find_label(image_path, dataset_path):

        image_path = Path(image_path)
        dataset_path = Path(dataset_path)

        relative_path = image_path.relative_to(dataset_path)
        parts = list(relative_path.parts)

        for index, part in enumerate(parts):

            if part.lower() == "images":

                label_parts = parts.copy()
                label_parts[index] = "labels"

                label_path = (
                    dataset_path / Path(*label_parts)
                ).with_suffix(".txt")

                if label_path.exists():
                    return label_path

        same_folder_label = image_path.with_suffix(".txt")

        if same_folder_label.exists():
            return same_folder_label

        return None

    @staticmethod
    def _get_output_relative_path(relative_path):
        """
        Remove the images/ directory from relative path
        so output follows standard YOLO structure.
        """

        parts = list(relative_path.parts)

        for index, part in enumerate(parts):

            if part.lower() == "images":
                parts.pop(index)
                break

        return Path(*parts)

    def augment_dataset(
        self,
        dataset_path,
        output_dir,
        augmentations_per_image=1,
        operations=None,
        include_original=True
    ):

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir)

        if not dataset_path.exists() or not dataset_path.is_dir():
            raise ValueError("Dataset directory does not exist.")

        if augmentations_per_image < 1:
            raise ValueError(
                "augmentations_per_image must be at least 1."
            )

        operations = list(
            operations if operations is not None
            else self.DEFAULT_OPERATIONS
        )

        self.validate_operations(operations)

        image_files = sorted(
            path for path in dataset_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and output_dir not in path.parents
        )

        if not image_files:
            raise ValueError("No supported images found in dataset.")

        images_output = output_dir / "images"
        labels_output = output_dir / "labels"

        images_output.mkdir(parents=True, exist_ok=True)
        labels_output.mkdir(parents=True, exist_ok=True)

        generated_images = 0
        generated_labels = 0
        missing_labels = 0
        errors = []

        for image_path in image_files:

            relative_path = image_path.relative_to(dataset_path)

            # FIX: Remove images/ from output relative path.
            output_relative = self._get_output_relative_path(
                relative_path
            )

            label_path = self._find_label(
                image_path,
                dataset_path
            )

            label_text = None

            if label_path:
                label_text = label_path.read_text(
                    encoding="utf-8"
                )

            elif "images" in [
                part.lower() for part in relative_path.parts
            ]:
                missing_labels += 1

            variants = []

            if include_original:
                variants.append(("original", []))

            for index in range(augmentations_per_image):

                selected_operations = (
                    self.random.sample(
                        operations,
                        k=self.random.randint(1, len(operations))
                    )
                    if operations else []
                )

                variants.append((
                    f"aug_{index + 1}",
                    selected_operations
                ))

            for suffix, selected_operations in variants:

                try:

                    variant_path = output_relative.with_name(
                        f"{output_relative.stem}_{suffix}"
                        f"{output_relative.suffix}"
                    )

                    output_image = images_output / variant_path

                    if suffix == "original":

                        with Image.open(image_path) as source:
                            image = ImageOps.exif_transpose(
                                source
                            ).convert("RGB")

                    else:
                        image = self.augment_image(
                            image_path,
                            operations=selected_operations
                        )

                    output_image.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    image.save(output_image)
                    generated_images += 1

                    if label_text is not None:

                        if suffix == "original":
                            transformed_label = label_text

                        else:
                            transformed_label = (
                                self.transform_yolo_label(
                                    label_text,
                                    selected_operations
                                )
                            )

                        output_label = (
                            labels_output /
                            variant_path.with_suffix(".txt")
                        )

                        output_label.parent.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        output_label.write_text(
                            transformed_label,
                            encoding="utf-8"
                        )

                        generated_labels += 1

                except Exception as exc:

                    errors.append({
                        "image": str(image_path),
                        "variant": suffix,
                        "error": str(exc),
                    })

        return {
            "total_source_images": len(image_files),
            "generated_images": generated_images,
            "generated_labels": generated_labels,
            "images_without_labels": missing_labels,
            "errors": errors,
            "output_dir": str(output_dir),
        }
