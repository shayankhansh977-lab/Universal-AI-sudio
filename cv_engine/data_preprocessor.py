
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


class CVDataPreprocessor:
    """
    Prepare image datasets for Computer Vision training.

    Features:
        - Resize images using stretch or letterbox
        - RGB and grayscale conversion
        - Normalize images to float32 [0, 1]
        - Transform YOLO detection and segmentation labels
        - Preserve dataset folder structure
        - Skip corrupted images
        - Split datasets into train / val / test
    """

    def __init__(
        self,
        image_size=(640, 640),
        color_mode="RGB",
        resize_mode="letterbox",
        output_format="jpg",
        jpeg_quality=95
    ):
        if (
            not isinstance(image_size, (tuple, list))
            or len(image_size) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in image_size
            )
        ):
            raise ValueError("image_size must be (width, height) with positive integers.")

        if color_mode not in {"RGB", "GRAYSCALE"}:
            raise ValueError("color_mode must be RGB or GRAYSCALE.")

        if resize_mode not in {"stretch", "letterbox"}:
            raise ValueError("resize_mode must be stretch or letterbox.")

        if output_format.lower() not in {"jpg", "jpeg", "png"}:
            raise ValueError("output_format must be jpg, jpeg or png.")

        if (
            isinstance(jpeg_quality, bool)
            or not isinstance(jpeg_quality, int)
            or not 1 <= jpeg_quality <= 100
        ):
            raise ValueError("jpeg_quality must be between 1 and 100.")

        self.image_size = tuple(image_size)
        self.color_mode = color_mode
        self.resize_mode = resize_mode
        self.output_format = output_format.lower()
        self.jpeg_quality = jpeg_quality

    @staticmethod
    def get_image_files(dataset_path):
        """Find supported image files recursively."""

        dataset_path = Path(dataset_path)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset path does not exist: {dataset_path}"
            )

        if not dataset_path.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {dataset_path}"
            )

        return sorted(
            path for path in dataset_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def preprocess_image(self, image_path):
        """
        Load and preprocess one image.

        Returns:
            processed_image: PIL Image
            metadata: preprocessing information
        """

        image_path = Path(image_path)

        if not image_path.exists() or not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            with Image.open(image_path) as source:
                source.load()
                original_width, original_height = source.size

                if original_width <= 0 or original_height <= 0:
                    raise ValueError("Invalid image dimensions.")

                if self.color_mode == "RGB":
                    image = source.convert("RGB")
                else:
                    image = source.convert("L")

        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid or corrupted image: {image_path}") from exc

        target_width, target_height = self.image_size

        scale_x = target_width / original_width
        scale_y = target_height / original_height
        pad_left = 0
        pad_top = 0

        if self.resize_mode == "stretch":
            image = image.resize(
                (target_width, target_height),
                Image.Resampling.LANCZOS
            )

        else:
            scale = min(scale_x, scale_y)

            resized_width = max(1, round(original_width * scale))
            resized_height = max(1, round(original_height * scale))

            image = image.resize(
                (resized_width, resized_height),
                Image.Resampling.LANCZOS
            )

            pad_left = (target_width - resized_width) // 2
            pad_top = (target_height - resized_height) // 2

            fill = (0, 0, 0) if self.color_mode == "RGB" else 0

            canvas = Image.new(
                image.mode,
                (target_width, target_height),
                fill
            )

            canvas.paste(image, (pad_left, pad_top))
            image = canvas

        metadata = {
            "original_width": original_width,
            "original_height": original_height,
            "processed_width": target_width,
            "processed_height": target_height,
            "color_mode": self.color_mode,
            "resize_mode": self.resize_mode,
            "scale_x": (
                target_width / original_width
                if self.resize_mode == "stretch"
                else resized_width / original_width
            ),
            "scale_y": (
                target_height / original_height
                if self.resize_mode == "stretch"
                else resized_height / original_height
            ),
            "pad_left": pad_left,
            "pad_top": pad_top
        }

        return image, metadata

    @staticmethod
    def normalize_image(image):
        """
        Convert a PIL image or NumPy array to float32 [0, 1].

        The returned array is for model input.
        Saved PNG/JPG images remain standard uint8 images.
        """

        if isinstance(image, Image.Image):
            array = np.asarray(image)
        else:
            array = np.asarray(image)

        if array.size == 0:
            raise ValueError("Cannot normalize an empty image.")

        if array.dtype == np.uint8:
            normalized = array.astype(np.float32) / 255.0
        else:
            normalized = array.astype(np.float32)

            if not np.isfinite(normalized).all():
                raise ValueError("Image contains non-finite values.")

            if normalized.min() < 0 or normalized.max() > 255:
                raise ValueError("Image values must be between 0 and 255.")

            normalized = normalized / 255.0

        return normalized

    @staticmethod
    def transform_yolo_label(
        label_path,
        output_path,
        original_size,
        target_size,
        resize_mode="letterbox",
        pad_left=0,
        pad_top=0
    ):
        """
        Transform YOLO labels after image resizing.

        Supports:
            Detection: class x_center y_center width height
            Segmentation: class x1 y1 x2 y2 ...
        """

        label_path = Path(label_path)
        output_path = Path(output_path)

        if not label_path.exists():
            return {
                "success": False,
                "reason": "Label file not found."
            }

        original_width, original_height = original_size
        target_width, target_height = target_size

        if min(
            original_width,
            original_height,
            target_width,
            target_height
        ) <= 0:
            raise ValueError("Image dimensions must be positive.")

        if resize_mode not in {"stretch", "letterbox"}:
            raise ValueError("Unsupported resize mode.")

        if resize_mode == "stretch":
            scale_x = target_width / original_width
            scale_y = target_height / original_height
            pad_left = 0
            pad_top = 0
        else:
            scale = min(
                target_width / original_width,
                target_height / original_height
            )

            scale_x = scale
            scale_y = scale

        output_lines = []
        skipped_lines = []

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1
        ):
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            try:
                if len(parts) < 5:
                    raise ValueError("Not enough annotation values.")

                class_value = float(parts[0])

                if (
                    not np.isfinite(class_value)
                    or not class_value.is_integer()
                    or class_value < 0
                ):
                    raise ValueError("Invalid class ID.")

                class_id = int(class_value)
                coordinates = [float(value) for value in parts[1:]]

                if not np.isfinite(coordinates).all():
                    raise ValueError("Non-finite coordinates.")

                if any(value < 0 or value > 1 for value in coordinates):
                    raise ValueError("Coordinates outside normalized range.")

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

                    center_x_px = x * original_width
                    center_y_px = y * original_height
                    width_px = width * original_width
                    height_px = height * original_height

                    new_x = (
                        center_x_px * scale_x + pad_left
                    ) / target_width

                    new_y = (
                        center_y_px * scale_y + pad_top
                    ) / target_height

                    new_width = width_px * scale_x / target_width
                    new_height = height_px * scale_y / target_height

                    transformed = [
                        new_x, new_y, new_width, new_height
                    ]

                elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                    transformed = []

                    for index in range(0, len(coordinates), 2):
                        x = coordinates[index] * original_width
                        y = coordinates[index + 1] * original_height

                        new_x = (
                            x * scale_x + pad_left
                        ) / target_width

                        new_y = (
                            y * scale_y + pad_top
                        ) / target_height

                        transformed.extend([new_x, new_y])

                else:
                    raise ValueError("Invalid detection or polygon format.")

                if any(
                    value < -1e-9 or value > 1 + 1e-9
                    for value in transformed
                ):
                    raise ValueError("Transformed coordinates outside image.")

                transformed = [
                    min(1.0, max(0.0, value))
                    for value in transformed
                ]

                output_lines.append(
                    " ".join(
                        [str(class_id)]
                        + [
                            f"{value:.8f}".rstrip("0").rstrip(".")
                            for value in transformed
                        ]
                    )
                )

            except (ValueError, OverflowError) as exc:
                skipped_lines.append({
                    "line": line_number,
                    "error": str(exc)
                })

        output_path.parent.mkdir(parents=True, exist_ok=True)

        content = "\n".join(output_lines)

        if content:
            content += "\n"

        output_path.write_text(content, encoding="utf-8")

        return {
            "success": len(skipped_lines) == 0,
            "output_path": str(output_path),
            "annotations_saved": len(output_lines),
            "invalid_annotations": len(skipped_lines),
            "errors": skipped_lines
        }

    def preprocess_dataset(
        self,
        dataset_path,
        output_dir,
        labels_dir=None
    ):
        """
        Preprocess a complete image dataset.

        If labels_dir is supplied, it must contain YOLO TXT files
        using the same relative image folder structure.
        """

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir)

        image_files = self.get_image_files(dataset_path)

        if not image_files:
            raise ValueError("No supported images found.")

        labels_dir = Path(labels_dir) if labels_dir is not None else None

        if labels_dir is not None and not labels_dir.is_dir():
            raise NotADirectoryError(
                f"Labels directory not found: {labels_dir}"
            )

        processed = []
        errors = []
        total_labels = 0
        invalid_labels = 0

        for image_path in image_files:
            relative_path = image_path.relative_to(dataset_path)

            output_image_path = (
                output_dir
                / relative_path.parent
                / f"{image_path.stem}.{self.output_format}"
            )

            try:
                image, metadata = self.preprocess_image(image_path)

                output_image_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                if self.output_format in {"jpg", "jpeg"}:
                    image.save(
                        output_image_path,
                        format="JPEG",
                        quality=self.jpeg_quality
                    )
                else:
                    image.save(output_image_path, format="PNG")

                label_result = None

                if labels_dir is not None:
                    input_label_path = (
                        labels_dir
                        / relative_path.parent
                        / f"{image_path.stem}.txt"
                    )

                    if input_label_path.exists():
                        output_label_path = (
                            output_dir
                            / relative_path.parent
                            / f"{image_path.stem}.txt"
                        )

                        label_result = self.transform_yolo_label(
                            label_path=input_label_path,
                            output_path=output_label_path,
                            original_size=(
                                metadata["original_width"],
                                metadata["original_height"]
                            ),
                            target_size=self.image_size,
                            resize_mode=self.resize_mode,
                            pad_left=metadata["pad_left"],
                            pad_top=metadata["pad_top"]
                        )

                        total_labels += label_result["annotations_saved"]
                        invalid_labels += label_result["invalid_annotations"]

                processed.append({
                    "source": str(image_path),
                    "output": str(output_image_path),
                    "metadata": metadata,
                    "label_result": label_result
                })

            except (ValueError, OSError, UnidentifiedImageError) as exc:
                errors.append({
                    "image": str(image_path),
                    "error": str(exc)
                })

        return {
            "success": len(errors) == 0 and invalid_labels == 0,
            "total_images": len(image_files),
            "processed_images": len(processed),
            "failed_images": len(errors),
            "total_labels": total_labels,
            "invalid_labels": invalid_labels,
            "output_dir": str(output_dir),
            "results": processed,
            "errors": errors
        }

    @staticmethod
    def split_dataset(
        dataset_path,
        output_dir,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        seed=42
    ):
        """
        Split an image dataset and matching YOLO labels.

        Expected optional label layout:
            dataset/images/...
            dataset/labels/...

        Output:
            output/images/train/...
            output/images/val/...
            output/images/test/...
            output/labels/train/...
            output/labels/val/...
            output/labels/test/...

        For classification folder datasets, class subfolders
        are preserved under each split.
        """

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir)

        if not dataset_path.is_dir():
            raise NotADirectoryError(
                f"Dataset directory not found: {dataset_path}"
            )

        ratios = [train_ratio, val_ratio, test_ratio]

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
            for value in ratios
        ):
            raise ValueError("Split ratios must be non-negative numbers.")

        if not np.isclose(sum(ratios), 1.0):
            raise ValueError("Train, validation and test ratios must sum to 1.")

        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
        ):
            raise ValueError("seed must be an integer.")

        images_root = (
            dataset_path / "images"
            if (dataset_path / "images").is_dir()
            else dataset_path
        )

        labels_root = (
            dataset_path / "labels"
            if (dataset_path / "labels").is_dir()
            else None
        )

        image_files = sorted(
            path for path in images_root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not image_files:
            raise ValueError("No images found for splitting.")

        rng = random.Random(seed)
        shuffled = image_files.copy()
        rng.shuffle(shuffled)

        total = len(shuffled)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)

        splits = {
            "train": shuffled[:train_count],
            "val": shuffled[train_count:train_count + val_count],
            "test": shuffled[train_count + val_count:]
        }

        copied_labels = 0

        for split_name, files in splits.items():
            for image_path in files:
                relative_path = image_path.relative_to(images_root)

                image_destination = (
                    output_dir / "images" / split_name / relative_path
                )

                image_destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.copy2(image_path, image_destination)

                if labels_root is not None:
                    label_path = (
                        labels_root
                        / relative_path.parent
                        / f"{image_path.stem}.txt"
                    )

                    if label_path.exists():
                        label_destination = (
                            output_dir
                            / "labels"
                            / split_name
                            / relative_path.parent
                            / f"{image_path.stem}.txt"
                        )

                        label_destination.parent.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        shutil.copy2(label_path, label_destination)
                        copied_labels += 1

        return {
            "success": True,
            "total_images": total,
            "train_images": len(splits["train"]),
            "val_images": len(splits["val"]),
            "test_images": len(splits["test"]),
            "labels_copied": copied_labels,
            "output_dir": str(output_dir),
            "seed": seed
        }
