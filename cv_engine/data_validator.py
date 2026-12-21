
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tiff", ".tif"
}

SPLIT_NAMES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test"
}


# ==========================================
# BASIC HELPERS
# ==========================================

def get_image_files(folder):
    """Find all supported image files recursively."""

    folder = Path(folder)

    if not folder.exists():
        return []

    return [
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def get_sha256(file_path):
    """Calculate file hash for exact duplicate detection."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_image_file(image_path):
    """Check image integrity."""

    try:
        with Image.open(image_path) as image:
            image.verify()

        return True

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):
        return False


def get_split_name(folder_name):
    """Normalize common dataset split folder names."""

    return SPLIT_NAMES.get(folder_name.lower())


# ==========================================
# DATASET STRUCTURE DETECTION
# ==========================================

def detect_dataset_format(dataset_path):
    """
    Detect likely dataset organization.

    Supported:
        YOLO detection: images/ and labels/
        Classification: train/cat, val/dog
        Generic: image files without known structure
    """

    root = Path(dataset_path)

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    folder_names = {
        path.name.lower()
        for path in root.iterdir()
        if path.is_dir()
    }

    if "images" in folder_names and "labels" in folder_names:
        return "yolo_detection"

    split_folders = [
        path for path in root.iterdir()
        if path.is_dir() and get_split_name(path.name)
    ]

    if split_folders:

        has_class_folders = any(
            any(child.is_dir() for child in split.iterdir())
            for split in split_folders
        )

        if has_class_folders:
            return "image_classification"

    if any(
        path.is_dir()
        for path in root.iterdir()
    ):
        return "folder_based"

    return "generic"


# ==========================================
# YOLO ANNOTATION VALIDATION
# ==========================================

def validate_yolo_annotation(
    label_path,
    number_of_classes=None
):
    """
    Validate YOLO detection annotation format.

    Each non-empty line should contain:
        class_id x_center y_center width height

    Coordinates must be normalized between 0 and 1.
    """

    label_path = Path(label_path)

    result = {
        "file": str(label_path),
        "valid": True,
        "empty": False,
        "errors": []
    }

    try:

        content = label_path.read_text(
            encoding="utf-8"
        )

        lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

        if not lines:

            result["empty"] = True
            result["errors"].append(
                "Annotation file is empty."
            )

            result["valid"] = False

            return result

        for line_number, line in enumerate(lines, start=1):

            values = line.split()

            if len(values) != 5:

                result["errors"].append(
                    f"Line {line_number}: "
                    "Expected 5 values."
                )

                continue

            try:

                class_value = float(values[0])
                coordinates = [
                    float(value)
                    for value in values[1:]
                ]

            except ValueError:

                result["errors"].append(
                    f"Line {line_number}: "
                    "Non-numeric annotation value."
                )

                continue

            if (
                not class_value.is_integer()
                or class_value < 0
            ):

                result["errors"].append(
                    f"Line {line_number}: "
                    "Class ID must be a non-negative integer."
                )

            elif (
                number_of_classes is not None
                and class_value >= number_of_classes
            ):

                result["errors"].append(
                    f"Line {line_number}: "
                    "Class ID exceeds configured class count."
                )

            x_center, y_center, width, height = coordinates

            if not all(
                0 <= value <= 1
                for value in coordinates
            ):

                result["errors"].append(
                    f"Line {line_number}: "
                    "Coordinates must be between 0 and 1."
                )

            if width <= 0 or height <= 0:

                result["errors"].append(
                    f"Line {line_number}: "
                    "Bounding box width and height must be positive."
                )

            if (
                0 <= x_center <= 1
                and 0 <= y_center <= 1
                and width > 0
                and height > 0
                and (
                    x_center - width / 2 < -1e-6
                    or x_center + width / 2 > 1 + 1e-6
                    or y_center - height / 2 < -1e-6
                    or y_center + height / 2 > 1 + 1e-6
                )
            ):

                result["errors"].append(
                    f"Line {line_number}: "
                    "Bounding box extends outside image boundaries."
                )

        result["valid"] = len(result["errors"]) == 0

        return result

    except (OSError, UnicodeError) as error:

        result["valid"] = False
        result["errors"].append(str(error))

        return result


# ==========================================
# YOLO DATASET VALIDATION
# ==========================================

def validate_yolo_dataset(dataset_path):
    """
    Validate YOLO images/labels directory structure.
    Supports both flat and train/val/test layouts.
    """

    root = Path(dataset_path)

    image_root = root / "images"
    label_root = root / "labels"

    if not image_root.is_dir() or not label_root.is_dir():

        return {
            "format": "yolo_detection",
            "valid": False,
            "errors": [
                "Expected images/ and labels/ directories."
            ],
            "missing_labels": [],
            "orphan_labels": [],
            "empty_labels": [],
            "invalid_annotations": [],
            "total_images": 0,
            "total_labels": 0
        }

    images = get_image_files(image_root)

    labels = list(label_root.rglob("*.txt"))

    image_map = {}

    for image_path in images:

        relative = image_path.relative_to(image_root)

        expected_label = (
            label_root / relative
        ).with_suffix(".txt")

        image_map[expected_label.resolve()] = image_path

    label_map = {
        path.resolve(): path
        for path in labels
    }

    missing_labels = [
        str(image_path)
        for label_path, image_path in image_map.items()
        if label_path not in label_map
    ]

    orphan_labels = [
        str(label_path)
        for label_path in label_map
        if label_path not in image_map
    ]

    empty_labels = []
    invalid_annotations = []
    valid_annotation_count = 0

    for label_path in labels:

        result = validate_yolo_annotation(label_path)

        if result["empty"]:
            empty_labels.append(str(label_path))

        elif result["valid"]:
            valid_annotation_count += 1

        else:
            invalid_annotations.append(result)

    errors = []

    if not images:
        errors.append("No images found in images directory.")

    if missing_labels:
        errors.append(
            f"{len(missing_labels)} images have missing labels."
        )

    if orphan_labels:
        errors.append(
            f"{len(orphan_labels)} orphan label files found."
        )

    if empty_labels:
        errors.append(
            f"{len(empty_labels)} empty annotation files found."
        )

    if invalid_annotations:
        errors.append(
            f"{len(invalid_annotations)} invalid annotation files found."
        )

    return {
        "format": "yolo_detection",
        "valid": len(errors) == 0,
        "errors": errors,
        "total_images": len(images),
        "total_labels": len(labels),
        "valid_annotation_files": valid_annotation_count,
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "empty_labels": empty_labels,
        "invalid_annotations": invalid_annotations
    }


# ==========================================
# CLASSIFICATION DATASET VALIDATION
# ==========================================

def validate_classification_dataset(dataset_path):
    """
    Validate folder-based classification datasets.

    Example:
        dataset/
            train/
                cat/
                dog/
            val/
                cat/
                dog/
            test/
                cat/
                dog/
    """

    root = Path(dataset_path)

    splits = {}

    class_counts = Counter()
    empty_class_folders = []
    invalid_images = []

    errors = []
    warnings = []

    split_directories = [
        path for path in root.iterdir()
        if path.is_dir() and get_split_name(path.name)
    ]

    for split_path in split_directories:

        split_name = get_split_name(split_path.name)

        splits.setdefault(split_name, {})

        class_directories = [
            path for path in split_path.iterdir()
            if path.is_dir()
        ]

        for class_folder in class_directories:

            image_files = get_image_files(class_folder)

            splits[split_name][class_folder.name] = len(
                image_files
            )

            if not image_files:

                empty_class_folders.append(
                    str(class_folder)
                )

            for image_path in image_files:

                if not validate_image_file(image_path):

                    invalid_images.append(
                        str(image_path)
                    )

                else:

                    class_counts[class_folder.name] += 1

    if "train" not in splits:

        errors.append("Training split is missing.")

    if len(class_counts) < 2:

        errors.append(
            "Classification dataset should contain at least two classes."
        )

    if "validation" not in splits:

        warnings.append(
            "Validation split is missing."
        )

    if "test" not in splits:

        warnings.append(
            "Test split is missing."
        )

    train_classes = set(splits.get("train", {}).keys())

    for split_name in ("validation", "test"):

        split_classes = set(
            splits.get(split_name, {}).keys()
        )

        if split_classes and split_classes != train_classes:

            warnings.append(
                f"{split_name} classes do not match training classes."
            )

    if empty_class_folders:

        warnings.append(
            f"{len(empty_class_folders)} empty class folders found."
        )

    if invalid_images:

        errors.append(
            f"{len(invalid_images)} corrupted images found."
        )

    imbalance_ratio = None

    if class_counts:

        smallest = min(class_counts.values())
        largest = max(class_counts.values())

        imbalance_ratio = round(
            largest / smallest, 2
        ) if smallest else None

        if imbalance_ratio is not None and imbalance_ratio >= 3:

            warnings.append(
                f"Class imbalance detected. Largest/smallest ratio: "
                f"{imbalance_ratio}:1."
            )

    return {
        "format": "image_classification",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "splits": splits,
        "class_distribution": dict(class_counts),
        "number_of_classes": len(class_counts),
        "imbalance_ratio": imbalance_ratio,
        "empty_class_folders": empty_class_folders,
        "invalid_images": invalid_images
    }


# ==========================================
# DUPLICATE FILE VALIDATION
# ==========================================

def find_duplicate_files(dataset_path):
    """Find exact duplicate image files."""

    image_files = get_image_files(dataset_path)

    hash_groups = defaultdict(list)

    for image_path in image_files:

        try:

            file_hash = get_sha256(image_path)

            hash_groups[file_hash].append(
                str(image_path)
            )

        except OSError:
            continue

    duplicates = []

    for file_hash, paths in hash_groups.items():

        if len(paths) > 1:

            duplicates.append({
                "hash": file_hash,
                "count": len(paths),
                "files": paths
            })

    return duplicates


# ==========================================
# DATASET READINESS SCORE
# ==========================================

def calculate_readiness_score(report):
    """
    Calculate a heuristic dataset quality score.

    This is a quality indicator, not a prediction
    of model accuracy or training success.
    """

    score = 100
    issues = []

    for error in report.get("errors", []):

        score -= 15
        issues.append(error)

    for warning in report.get("warnings", []):

        score -= 5
        issues.append(warning)

    duplicate_count = len(
        report.get("duplicate_files", [])
    )

    if duplicate_count:

        score -= min(duplicate_count * 2, 15)

        issues.append(
            f"{duplicate_count} duplicate image groups detected."
        )

    score = max(0, min(100, score))

    if score >= 85:
        status = "Ready"

    elif score >= 60:
        status = "Needs Improvement"

    else:
        status = "Not Ready"

    return {
        "score": score,
        "status": status,
        "issues": issues,
        "note": (
            "Heuristic dataset quality score. "
            "It does not guarantee model accuracy."
        )
    }


# ==========================================
# MAIN DATASET VALIDATOR
# ==========================================

def validate_dataset(dataset_path):
    """
    Run complete dataset validation.

    Automatically selects YOLO or classification
    validation based on folder structure.
    """

    root = Path(dataset_path)

    if not root.exists() or not root.is_dir():

        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    dataset_format = detect_dataset_format(root)

    errors = []
    warnings = []

    if dataset_format == "yolo_detection":

        task_report = validate_yolo_dataset(root)

    elif dataset_format == "image_classification":

        task_report = validate_classification_dataset(root)

    else:

        task_report = {
            "format": dataset_format,
            "valid": False,
            "errors": [
                "Dataset structure is not recognized as a "
                "standard YOLO or classification dataset."
            ],
            "warnings": [
                "Generic image folders need labels or a "
                "supported dataset structure before training."
            ]
        }

    errors.extend(task_report.get("errors", []))
    warnings.extend(task_report.get("warnings", []))

    duplicate_files = find_duplicate_files(root)

    if duplicate_files:

        warnings.append(
            f"{len(duplicate_files)} duplicate image groups detected."
        )

    if dataset_format in (
        "yolo_detection",
        "image_classification"
    ):

        for image_path in get_image_files(root):

            if not validate_image_file(image_path):

                # Avoid repeating classification errors.
                if image_path.as_posix() not in str(
                    task_report.get("invalid_images", [])
                ):

                    if dataset_format == "yolo_detection":

                        warnings.append(
                            f"Invalid image detected: {image_path}"
                        )

    report = {
        "dataset_path": str(root.resolve()),
        "detected_format": dataset_format,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "task_validation": task_report,
        "duplicate_files": duplicate_files
    }

    report["readiness"] = calculate_readiness_score(
        report
    )

    return report
