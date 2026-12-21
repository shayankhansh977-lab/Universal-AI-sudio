
import os
import zipfile
import shutil
import hashlib
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError


# ==========================================
# SUPPORTED FILE FORMATS
# ==========================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv"
}

ARCHIVE_EXTENSIONS = {".zip"}


# ==========================================
# DIRECTORY MANAGEMENT
# ==========================================

def create_dataset_directory(base_dir="uploads/cv_datasets"):
    """
    Create dataset storage directory.
    """

    directory = Path(base_dir)
    directory.mkdir(parents=True, exist_ok=True)

    return directory


# ==========================================
# FILE TYPE DETECTION
# ==========================================

def detect_file_type(file_name):
    """
    Identify whether uploaded file is image, video,
    archive or unsupported.
    """

    extension = Path(file_name).suffix.lower()

    if extension in IMAGE_EXTENSIONS:
        return "image"

    if extension in VIDEO_EXTENSIONS:
        return "video"

    if extension in ARCHIVE_EXTENSIONS:
        return "archive"

    return "unsupported"


# ==========================================
# IMAGE VALIDATION
# ==========================================

def validate_image(file_path):
    """
    Check whether image can be opened successfully.
    """

    try:
        with Image.open(file_path) as image:
            image.verify()

        return True

    except (UnidentifiedImageError, OSError, ValueError):
        return False


# ==========================================
# VIDEO VALIDATION
# ==========================================

def validate_video(file_path):
    """
    Check whether video can be opened.
    """

    capture = cv2.VideoCapture(str(file_path))

    if not capture.isOpened():
        capture.release()
        return False

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    capture.release()

    return frame_count > 0


# ==========================================
# FILE HASH
# ==========================================

def calculate_file_hash(file_path):
    """
    Generate SHA256 hash for duplicate detection.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ==========================================
# SAVE UPLOADED FILES
# ==========================================

def save_uploaded_files(uploaded_files, dataset_name="dataset"):
    """
    Save uploaded image/video/ZIP files.

    Returns:
        dataset_path
        upload_report
    """

    base_dir = create_dataset_directory()

    safe_name = Path(dataset_name).name.strip()

    if not safe_name:
        raise ValueError("Invalid dataset name.")

    dataset_path = base_dir / safe_name

    dataset_path.mkdir(parents=True, exist_ok=True)

    report = {
        "saved": [],
        "rejected": [],
        "images": 0,
        "videos": 0,
        "archives": 0
    }

    for uploaded_file in uploaded_files:

        file_name = Path(uploaded_file.name).name
        file_type = detect_file_type(file_name)

        if file_type == "unsupported":

            report["rejected"].append({
                "file": file_name,
                "reason": "Unsupported file format."
            })

            continue

        destination = dataset_path / file_name

        # Avoid overwriting files with same name.
        if destination.exists():

            destination = dataset_path / (
                f"{destination.stem}_{len(report['saved'])}"
                f"{destination.suffix}"
            )

        try:

            with open(destination, "wb") as output:

                if hasattr(uploaded_file, "getbuffer"):
                    output.write(uploaded_file.getbuffer())

                else:
                    output.write(uploaded_file.read())

            if file_type == "image":

                if not validate_image(destination):
                    destination.unlink(missing_ok=True)

                    report["rejected"].append({
                        "file": file_name,
                        "reason": "Invalid or corrupted image."
                    })

                    continue

                report["images"] += 1

            elif file_type == "video":

                if not validate_video(destination):
                    destination.unlink(missing_ok=True)

                    report["rejected"].append({
                        "file": file_name,
                        "reason": "Invalid or corrupted video."
                    })

                    continue

                report["videos"] += 1

            elif file_type == "archive":

                report["archives"] += 1

            report["saved"].append({
                "file": file_name,
                "type": file_type,
                "path": str(destination)
            })

        except Exception as error:

            destination.unlink(missing_ok=True)

            report["rejected"].append({
                "file": file_name,
                "reason": str(error)
            })

    return str(dataset_path), report


# ==========================================
# ZIP EXTRACTION
# ==========================================

def extract_dataset_zip(zip_path, output_dir):
    """
    Safely extract ZIP dataset.

    Prevents path traversal and excessive extraction.
    """

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    max_files = 100000
    max_uncompressed_size = 10 * 1024 * 1024 * 1024

    extracted_files = []

    try:

        with zipfile.ZipFile(zip_path, "r") as archive:

            members = archive.infolist()

            if len(members) > max_files:
                raise ValueError("ZIP contains too many files.")

            total_size = sum(item.file_size for item in members)

            if total_size > max_uncompressed_size:
                raise ValueError("ZIP extraction size exceeds 10 GB.")

            for member in members:

                if member.is_dir():
                    continue

                target = (output_dir / member.filename).resolve()

                if not target.is_relative_to(output_dir):
                    raise ValueError("Unsafe ZIP file path detected.")

            for member in members:

                if member.is_dir():
                    continue

                extracted_path = Path(
                    archive.extract(member, output_dir)
                )

                extracted_files.append(str(extracted_path))

        return {
            "success": True,
            "extracted_count": len(extracted_files),
            "files": extracted_files
        }

    except (zipfile.BadZipFile, OSError, ValueError) as error:

        return {
            "success": False,
            "error": str(error),
            "extracted_count": len(extracted_files),
            "files": extracted_files
        }


# ==========================================
# DATASET FILE SCANNER
# ==========================================

def scan_dataset(dataset_path):
    """
    Scan dataset folder and categorize files.
    """

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError("Dataset directory not found.")

    results = {
        "images": [],
        "videos": [],
        "archives": [],
        "unsupported": []
    }

    for file_path in dataset_path.rglob("*"):

        if not file_path.is_file():
            continue

        file_type = detect_file_type(file_path.name)

        if file_type == "image":
            results["images"].append(str(file_path))

        elif file_type == "video":
            results["videos"].append(str(file_path))

        elif file_type == "archive":
            results["archives"].append(str(file_path))

        else:
            results["unsupported"].append(str(file_path))

    return results


# ==========================================
# DATASET SUMMARY
# ==========================================

def get_dataset_summary(dataset_path):
    """
    Return basic dataset statistics.
    """

    files = scan_dataset(dataset_path)

    return {
        "dataset_path": str(dataset_path),
        "total_images": len(files["images"]),
        "total_videos": len(files["videos"]),
        "total_archives": len(files["archives"]),
        "total_unsupported": len(files["unsupported"]),
        "total_files": sum(len(value) for value in files.values())
    }
