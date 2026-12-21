from pathlib import Path
import json

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".mpeg", ".mpg"
}

SPLIT_NAMES = {
    "train", "training",
    "val", "valid", "validation",
    "test", "testing"
}


# =========================================================
# BASIC HELPERS
# =========================================================

def get_files(folder, extensions):
    """Return supported files recursively from a folder."""
    folder = Path(folder)

    if not folder.exists() or not folder.is_dir():
        return []

    return [
        file for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    ]


def get_split_folders(folder):
    """Find train/validation/test folders."""
    folder = Path(folder)

    if not folder.exists():
        return []

    return [
        item for item in folder.iterdir()
        if item.is_dir() and item.name.lower() in SPLIT_NAMES
    ]


def count_class_folders(folder, extensions):
    """
    Count class folders containing supported media files.

    Supports:
        dataset/
            cats/
            dogs/

    And:
        dataset/
            train/
                cats/
                dogs/
            val/
                cats/
                dogs/
    """
    folder = Path(folder)

    if not folder.exists() or not folder.is_dir():
        return 0, []

    split_folders = get_split_folders(folder)

    if split_folders:
        classes = set()

        for split_folder in split_folders:
            for class_folder in split_folder.iterdir():
                if not class_folder.is_dir():
                    continue

                media_files = get_files(class_folder, extensions)

                if media_files:
                    classes.add(class_folder.name)

        return len(classes), sorted(classes)

    classes = []

    for class_folder in folder.iterdir():
        if not class_folder.is_dir():
            continue

        media_files = get_files(class_folder, extensions)

        if media_files:
            classes.append(class_folder.name)

    return len(classes), sorted(classes)


# =========================================================
# YOLO ANNOTATION DETECTION
# =========================================================

def inspect_yolo_labels(labels_dir):
    """
    Inspect YOLO text annotations.

    Detection format:
        class_id x_center y_center width height

    Segmentation format:
        class_id x1 y1 x2 y2 x3 y3 ...
    """
    labels_dir = Path(labels_dir)

    report = {
        "annotation_type": None,
        "label_files": 0,
        "valid_detection_annotations": 0,
        "valid_segmentation_annotations": 0,
        "empty_label_files": 0,
        "invalid_lines": 0,
        "evidence": [],
        "warnings": []
    }

    if not labels_dir.exists():
        report["warnings"].append("YOLO labels directory does not exist.")
        return report

    label_files = list(labels_dir.rglob("*.txt"))
    report["label_files"] = len(label_files)

    detection_count = 0
    segmentation_count = 0
    invalid_count = 0
    empty_count = 0

    for label_file in label_files:

        try:
            content = label_file.read_text(
                encoding="utf-8",
                errors="ignore"
            )
        except OSError:
            invalid_count += 1
            continue

        lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

        if not lines:
            empty_count += 1
            continue

        for line in lines:

            parts = line.split()

            try:
                values = [float(value) for value in parts]
            except ValueError:
                invalid_count += 1
                continue

            if not values:
                invalid_count += 1
                continue

            class_id = values[0]

            if class_id < 0 or not class_id.is_integer():
                invalid_count += 1
                continue

            # YOLO object detection:
            # class_id + x_center + y_center + width + height
            if len(values) == 5:

                coordinates = values[1:]

                if all(0 <= value <= 1 for value in coordinates):
                    if coordinates[2] > 0 and coordinates[3] > 0:
                        detection_count += 1
                    else:
                        invalid_count += 1
                else:
                    invalid_count += 1

            # YOLO segmentation:
            # class_id + polygon coordinate pairs
            elif len(values) >= 7 and (len(values) - 1) % 2 == 0:

                coordinates = values[1:]

                if all(0 <= value <= 1 for value in coordinates):
                    segmentation_count += 1
                else:
                    invalid_count += 1

            else:
                invalid_count += 1

    report["valid_detection_annotations"] = detection_count
    report["valid_segmentation_annotations"] = segmentation_count
    report["empty_label_files"] = empty_count
    report["invalid_lines"] = invalid_count

    if detection_count and segmentation_count:
        report["warnings"].append(
            "Both detection and segmentation annotation formats were found."
        )

    elif segmentation_count:
        report["annotation_type"] = "image_segmentation"
        report["evidence"].append(
            "YOLO polygon annotations were detected."
        )

    elif detection_count:
        report["annotation_type"] = "object_detection"
        report["evidence"].append(
            "YOLO bounding-box annotations were detected."
        )

    if empty_count:
        report["warnings"].append(
            f"{empty_count} empty YOLO label file(s) were found."
        )

    if invalid_count:
        report["warnings"].append(
            f"{invalid_count} invalid annotation line(s) were found."
        )

    return report


# =========================================================
# VIDEO ANNOTATION INSPECTION
# =========================================================

def inspect_video_annotations(dataset_path):
    """
    Conservatively inspect JSON files for video annotations.

    Tracking requires an explicit track ID and bounding box.
    Detection requires a bounding box associated with a frame.
    """
    dataset_path = Path(dataset_path)

    result = {
        "annotation_type": None,
        "json_files_checked": 0,
        "evidence": [],
        "warnings": []
    }

    json_files = list(dataset_path.rglob("*.json"))

    found_tracking = False
    found_detection = False

    for json_file in json_files[:100]:

        try:
            with json_file.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue

        result["json_files_checked"] += 1

        def inspect_object(obj):
            nonlocal found_tracking, found_detection

            if isinstance(obj, dict):

                keys = {str(key).lower() for key in obj}

                has_track_id = (
                    "track_id" in keys or "trackid" in keys
                )

                has_bbox = any(
                    key in keys
                    for key in (
                        "bbox",
                        "bounding_box",
                        "boundingbox"
                    )
                )

                has_frame = any(
                    key in keys
                    for key in (
                        "frame",
                        "frame_id",
                        "frameid",
                        "frame_index",
                        "frameindex"
                    )
                )

                if has_bbox and has_frame:
                    if has_track_id:
                        found_tracking = True
                    else:
                        found_detection = True

                for value in obj.values():
                    inspect_object(value)

            elif isinstance(obj, list):
                for item in obj:
                    inspect_object(item)

        inspect_object(data)

    if found_tracking:
        result["annotation_type"] = "object_tracking"
        result["evidence"].append(
            "Video annotations contain frame information, bounding boxes, and track IDs."
        )

    elif found_detection:
        result["annotation_type"] = "video_object_detection"
        result["evidence"].append(
            "Video annotations contain frame information and bounding boxes."
        )

    elif result["json_files_checked"]:
        result["warnings"].append(
            "JSON files were found, but a supported video annotation structure was not identified."
        )

    return result


# =========================================================
# MAIN TASK DETECTOR
# =========================================================

def detect_cv_task(dataset_path):
    """
    Detect the most likely Computer Vision task from dataset structure.

    Returns:
        task
        confidence
        requires_user_confirmation
        candidates
        evidence
        warnings
        dataset_summary
    """
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset path does not exist: {dataset_path}"
        )

    if not dataset_path.is_dir():
        raise NotADirectoryError(
            f"Expected a dataset directory: {dataset_path}"
        )

    image_files = get_files(dataset_path, IMAGE_EXTENSIONS)
    video_files = get_files(dataset_path, VIDEO_EXTENSIONS)

    summary = {
        "total_images": len(image_files),
        "total_videos": len(video_files),
        "total_media_files": len(image_files) + len(video_files)
    }

    result = {
        "task": None,
        "confidence": 0.0,
        "requires_user_confirmation": True,
        "candidates": [],
        "evidence": [],
        "warnings": [],
        "dataset_summary": summary
    }

    if not image_files and not video_files:
        result["warnings"].append(
            "No supported image or video files were found."
        )
        return result

    # -----------------------------------------------------
    # 1. YOLO DATASET DETECTION
    # -----------------------------------------------------

    labels_directories = [
        folder for folder in dataset_path.rglob("*")
        if folder.is_dir() and folder.name.lower() == "labels"
    ]

    yolo_reports = []

    for labels_dir in labels_directories:

        images_dir = labels_dir.parent / "images"

        if images_dir.exists() and images_dir.is_dir():
            yolo_reports.append(
                inspect_yolo_labels(labels_dir)
            )

    detected_yolo_tasks = {
        report["annotation_type"]
        for report in yolo_reports
        if report["annotation_type"]
    }

    for report in yolo_reports:
        result["evidence"].extend(report["evidence"])
        result["warnings"].extend(report["warnings"])

    if len(detected_yolo_tasks) > 1:
        result["candidates"] = [
            "object_detection",
            "image_segmentation"
        ]
        result["warnings"].append(
            "Mixed YOLO detection and segmentation annotations were found. "
            "Please confirm the intended task."
        )
        return result

    if detected_yolo_tasks:
        task = next(iter(detected_yolo_tasks))

        result["task"] = task
        result["confidence"] = 0.95
        result["requires_user_confirmation"] = False
        result["candidates"] = [task]

        return result

    # -----------------------------------------------------
    # 2. VIDEO ANNOTATION DETECTION
    # -----------------------------------------------------

    if video_files:

        video_annotation = inspect_video_annotations(dataset_path)

        result["evidence"].extend(
            video_annotation["evidence"]
        )

        result["warnings"].extend(
            video_annotation["warnings"]
        )

        if video_annotation["annotation_type"]:

            task = video_annotation["annotation_type"]

            result["task"] = task
            result["confidence"] = 0.90
            result["requires_user_confirmation"] = False
            result["candidates"] = [task]

            return result

    # -----------------------------------------------------
    # 3. VIDEO CLASSIFICATION
    # -----------------------------------------------------

    if video_files and not image_files:

        video_classes, class_names = count_class_folders(
            dataset_path,
            VIDEO_EXTENSIONS
        )

        if video_classes >= 2:

            result["task"] = "video_classification"
            result["confidence"] = 0.90
            result["requires_user_confirmation"] = False
            result["candidates"] = ["video_classification"]

            result["evidence"].append(
                f"Found {video_classes} video class folders: "
                + ", ".join(class_names)
            )

            return result

        result["candidates"] = [
            "video_classification",
            "video_object_detection",
            "object_tracking"
        ]

        result["warnings"].append(
            "Videos were found without a clearly identifiable task or supported annotations. "
            "Please select the intended video task."
        )

        return result

    # -----------------------------------------------------
    # 4. IMAGE CLASSIFICATION
    # -----------------------------------------------------

    if image_files:

        image_classes, class_names = count_class_folders(
            dataset_path,
            IMAGE_EXTENSIONS
        )

        if image_classes >= 2:

            result["task"] = "image_classification"
            result["confidence"] = 0.90
            result["requires_user_confirmation"] = False
            result["candidates"] = ["image_classification"]

            result["evidence"].append(
                f"Found {image_classes} image class folders: "
                + ", ".join(class_names)
            )

            return result

    # -----------------------------------------------------
    # 5. MIXED OR UNLABELED DATASET
    # -----------------------------------------------------

    if image_files and video_files:

        result["candidates"] = [
            "image_classification",
            "object_detection",
            "image_segmentation",
            "video_classification",
            "video_object_detection",
            "object_tracking"
        ]

        result["warnings"].append(
            "Both images and videos were found. "
            "The intended task cannot be determined reliably."
        )

    else:

        result["candidates"] = [
            "image_classification",
            "object_detection",
            "image_segmentation"
        ]

        result["warnings"].append(
            "Images were found, but class folders or supported annotations "
            "were not detected. The intended task must be confirmed."
        )

    result["evidence"].append(
        "Dataset structure was inspected, but it does not provide enough "
        "information to identify a unique task."
    )

    return result


# =========================================================
# USER-FRIENDLY RECOMMENDATION
# =========================================================

def get_task_recommendation(dataset_path):
    """
    Return a user-friendly task detection report.
    """
    report = detect_cv_task(dataset_path)

    task_names = {
        "image_classification": "Image Classification",
        "object_detection": "Object Detection",
        "image_segmentation": "Image Segmentation",
        "video_classification": "Video Classification",
        "video_object_detection": "Video Object Detection",
        "object_tracking": "Object Tracking"
    }

    report["task_display_name"] = (
        task_names.get(report["task"], "Task Not Confirmed")
    )

    report["candidate_display_names"] = [
        task_names.get(task, task)
        for task in report["candidates"]
    ]

    if report["requires_user_confirmation"]:
        report["message"] = (
            "We could not confidently identify one task. "
            "Please select your intended Computer Vision task."
        )
    else:
        report["message"] = (
            f"Detected task: {report['task_display_name']}"
        )

    return report