
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import cv2
from PIL import Image, UnidentifiedImageError


# ==========================================
# SUPPORTED FORMATS
# ==========================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tiff", ".tif"
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv"
}

SPLIT_FOLDERS = {
    "train", "training",
    "val", "valid", "validation",
    "test", "testing"
}


# ==========================================
# BASIC HELPERS
# ==========================================

def get_file_size(file_path):
    """Return file size in bytes and MB."""

    size = Path(file_path).stat().st_size

    return {
        "bytes": size,
        "mb": round(size / (1024 * 1024), 3)
    }


def calculate_sha256(file_path):
    """Calculate SHA256 hash for duplicate detection."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def infer_class_name(file_path, dataset_path):
    """
    Infer class name from common dataset folder structures.

    Examples:
        dataset/cat/image.jpg -> cat
        dataset/train/cat/image.jpg -> cat
        dataset/validation/dog/image.jpg -> dog
    """

    path = Path(file_path)
    root = Path(dataset_path)

    try:
        relative = path.relative_to(root)
    except ValueError:
        return None

    parts = relative.parts

    if len(parts) < 2:
        return None

    first_folder = parts[0].lower()

    if first_folder in SPLIT_FOLDERS:

        if len(parts) >= 3:
            return parts[1]

        return None

    return parts[0]


# ==========================================
# IMAGE ANALYSIS
# ==========================================

def analyze_image(image_path):
    """
    Analyze one image.

    Returns dimensions, format, color mode,
    file size and image validity.
    """

    image_path = Path(image_path)

    try:
        with Image.open(image_path) as image:

            image.verify()

        with Image.open(image_path) as image:

            width, height = image.size

            return {
                "file_name": image_path.name,
                "path": str(image_path),
                "valid": True,
                "format": image.format,
                "width": width,
                "height": height,
                "channels": len(image.getbands()),
                "color_mode": image.mode,
                "aspect_ratio": round(width / height, 3)
                if height else None,
                "file_size": get_file_size(image_path)
            }

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        ZeroDivisionError
    ) as error:

        return {
            "file_name": image_path.name,
            "path": str(image_path),
            "valid": False,
            "error": str(error)
        }


# ==========================================
# VIDEO ANALYSIS
# ==========================================

def analyze_video(video_path):
    """
    Analyze one video.

    Returns resolution, FPS, duration and frame count.
    """

    video_path = Path(video_path)

    capture = cv2.VideoCapture(str(video_path))

    try:

        if not capture.isOpened():

            return {
                "file_name": video_path.name,
                "path": str(video_path),
                "valid": False,
                "error": "Unable to open video."
            }

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        duration = (
            frame_count / fps
            if fps > 0 else 0
        )

        valid = (
            width > 0
            and height > 0
            and frame_count > 0
            and fps > 0
        )

        return {
            "file_name": video_path.name,
            "path": str(video_path),
            "valid": valid,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration_seconds": round(duration, 2),
            "file_size": get_file_size(video_path)
        }

    except (OSError, ValueError) as error:

        return {
            "file_name": video_path.name,
            "path": str(video_path),
            "valid": False,
            "error": str(error)
        }

    finally:
        capture.release()


# ==========================================
# DATASET SCANNER
# ==========================================

def scan_media_files(dataset_path):
    """Find all supported images and videos."""

    root = Path(dataset_path)

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset not found: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Dataset path is not a directory: {root}"
        )

    images = []
    videos = []
    unsupported = []

    for file_path in root.rglob("*"):

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension in IMAGE_EXTENSIONS:
            images.append(file_path)

        elif extension in VIDEO_EXTENSIONS:
            videos.append(file_path)

        elif extension != ".zip":
            unsupported.append(file_path)

    return {
        "images": images,
        "videos": videos,
        "unsupported": unsupported
    }


# ==========================================
# IMAGE DUPLICATE DETECTION
# ==========================================

def find_duplicate_images(image_paths):
    """
    Find exact duplicate images using SHA256.

    Returns groups of files with identical content.
    """

    hash_groups = defaultdict(list)

    for image_path in image_paths:

        try:
            file_hash = calculate_sha256(image_path)

            hash_groups[file_hash].append(str(image_path))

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
# DATASET ANALYSIS
# ==========================================

def analyze_dataset(dataset_path, detect_duplicates=True):
    """
    Complete image and video dataset analysis.

    Returns:
        Dataset statistics
        Image details
        Video details
        Class distribution
        Duplicate report
        Invalid file report
    """

    root = Path(dataset_path)

    files = scan_media_files(root)

    image_results = []
    video_results = []

    image_formats = Counter()
    color_modes = Counter()
    image_dimensions = Counter()
    video_resolutions = Counter()

    class_distribution = Counter()

    valid_images = 0
    invalid_images = 0

    valid_videos = 0
    invalid_videos = 0

    total_size_bytes = 0

    # --------------------------------------
    # IMAGE ANALYSIS
    # --------------------------------------

    for image_path in files["images"]:

        result = analyze_image(image_path)

        image_results.append(result)

        try:
            total_size_bytes += image_path.stat().st_size
        except OSError:
            pass

        if result["valid"]:

            valid_images += 1

            image_formats[result["format"]] += 1

            color_modes[result["color_mode"]] += 1

            image_dimensions[
                f"{result['width']}x{result['height']}"
            ] += 1

            class_name = infer_class_name(
                image_path, root
            )

            if class_name:
                class_distribution[class_name] += 1

        else:
            invalid_images += 1

    # --------------------------------------
    # VIDEO ANALYSIS
    # --------------------------------------

    total_video_duration = 0
    total_video_frames = 0

    for video_path in files["videos"]:

        result = analyze_video(video_path)

        video_results.append(result)

        try:
            total_size_bytes += video_path.stat().st_size
        except OSError:
            pass

        if result["valid"]:

            valid_videos += 1

            video_resolutions[
                result["resolution"]
            ] += 1

            total_video_duration += (
                result["duration_seconds"]
            )

            total_video_frames += result["frame_count"]

            class_name = infer_class_name(
                video_path, root
            )

            if class_name:
                class_distribution[class_name] += 1

        else:
            invalid_videos += 1

    # --------------------------------------
    # DUPLICATE DETECTION
    # --------------------------------------

    duplicates = []

    if detect_duplicates:

        valid_image_paths = [
            item["path"]
            for item in image_results
            if item["valid"]
        ]

        duplicates = find_duplicate_images(
            valid_image_paths
        )

    # --------------------------------------
    # INVALID FILE REPORT
    # --------------------------------------

    invalid_files = [
        item for item in image_results
        if not item["valid"]
    ]

    invalid_files.extend([
        item for item in video_results
        if not item["valid"]
    ])

    # --------------------------------------
    # FINAL REPORT
    # --------------------------------------

    total_images = len(files["images"])
    total_videos = len(files["videos"])

    total_media = total_images + total_videos

    report = {
        "dataset_path": str(root.resolve()),

        "summary": {
            "total_files": total_media,
            "total_images": total_images,
            "total_videos": total_videos,
            "valid_images": valid_images,
            "invalid_images": invalid_images,
            "valid_videos": valid_videos,
            "invalid_videos": invalid_videos,
            "unsupported_files": len(files["unsupported"]),
            "total_size_mb": round(
                total_size_bytes / (1024 * 1024), 3
            )
        },

        "image_statistics": {
            "formats": dict(image_formats),
            "color_modes": dict(color_modes),
            "dimensions": dict(image_dimensions)
        },

        "video_statistics": {
            "resolutions": dict(video_resolutions),
            "total_duration_seconds": round(
                total_video_duration, 2
            ),
            "total_frames": total_video_frames
        },

        "class_distribution": dict(class_distribution),

        "duplicate_images": duplicates,

        "duplicate_groups": len(duplicates),

        "invalid_files": invalid_files,

        "unsupported_files": [
            str(path) for path in files["unsupported"]
        ],

        "image_details": image_results,

        "video_details": video_results
    }

    return report


# ==========================================
# SAVE ANALYSIS REPORT
# ==========================================

def save_analysis_report(
    report,
    output_path="outputs/cv_dataset_report.json"
):
    """Save analysis report as JSON."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return str(output_path)
