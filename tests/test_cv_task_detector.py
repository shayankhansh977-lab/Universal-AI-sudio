from pathlib import Path

import pytest
from PIL import Image

from cv_engine.task_detector import (
    detect_cv_task,
    get_task_recommendation
)


# =====================================================
# HELPERS
# =====================================================

def create_image(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (100, 100), color="white")
    image.save(path)


def create_yolo_dataset(root, annotation):
    images_dir = root / "images" / "train"
    labels_dir = root / "labels" / "train"

    create_image(images_dir / "image1.jpg")

    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / "image1.txt").write_text(
        annotation,
        encoding="utf-8"
    )


# =====================================================
# TEST 1: IMAGE CLASSIFICATION
# =====================================================

def test_image_classification_detection(tmp_path):

    create_image(tmp_path / "train" / "cats" / "cat1.jpg")
    create_image(tmp_path / "train" / "dogs" / "dog1.jpg")

    create_image(tmp_path / "val" / "cats" / "cat2.jpg")
    create_image(tmp_path / "val" / "dogs" / "dog2.jpg")

    result = detect_cv_task(tmp_path)

    assert result["task"] == "image_classification"
    assert result["requires_user_confirmation"] is False
    assert result["confidence"] > 0.5

    print("\nIMAGE CLASSIFICATION TEST PASSED")


# =====================================================
# TEST 2: YOLO OBJECT DETECTION
# =====================================================

def test_object_detection(tmp_path):

    create_yolo_dataset(
        tmp_path,
        "0 0.50 0.50 0.30 0.40"
    )

    result = detect_cv_task(tmp_path)

    assert result["task"] == "object_detection"
    assert result["requires_user_confirmation"] is False

    print("\nOBJECT DETECTION TEST PASSED")


# =====================================================
# TEST 3: YOLO IMAGE SEGMENTATION
# =====================================================

def test_image_segmentation(tmp_path):

    create_yolo_dataset(
        tmp_path,
        "0 0.20 0.20 0.80 0.20 0.70 0.80"
    )

    result = detect_cv_task(tmp_path)

    assert result["task"] == "image_segmentation"
    assert result["requires_user_confirmation"] is False

    print("\nIMAGE SEGMENTATION TEST PASSED")


# =====================================================
# TEST 4: VIDEO CLASSIFICATION
# =====================================================

def test_video_classification(tmp_path):

    cats = tmp_path / "train" / "cats"
    dogs = tmp_path / "train" / "dogs"

    cats.mkdir(parents=True)
    dogs.mkdir(parents=True)

    # Dummy files are enough for testing folder detection.
    (cats / "cat_video.mp4").write_bytes(b"test")
    (dogs / "dog_video.mp4").write_bytes(b"test")

    result = detect_cv_task(tmp_path)

    assert result["task"] == "video_classification"
    assert result["requires_user_confirmation"] is False

    print("\nVIDEO CLASSIFICATION TEST PASSED")


# =====================================================
# TEST 5: UNLABELED IMAGES
# =====================================================

def test_unlabeled_images_require_confirmation(tmp_path):

    create_image(tmp_path / "images" / "image1.jpg")
    create_image(tmp_path / "images" / "image2.jpg")

    result = detect_cv_task(tmp_path)

    assert result["task"] is None
    assert result["requires_user_confirmation"] is True

    assert "object_detection" in result["candidates"]
    assert "image_classification" in result["candidates"]

    print("\nUNLABELED IMAGES TEST PASSED")


# =====================================================
# TEST 6: UNLABELED VIDEOS
# =====================================================

def test_unlabeled_videos_require_confirmation(tmp_path):

    (tmp_path / "video1.mp4").write_bytes(b"test")
    (tmp_path / "video2.mp4").write_bytes(b"test")

    result = detect_cv_task(tmp_path)

    assert result["task"] is None
    assert result["requires_user_confirmation"] is True

    assert "object_tracking" in result["candidates"]
    assert "video_classification" in result["candidates"]

    print("\nUNLABELED VIDEOS TEST PASSED")


# =====================================================
# TEST 7: EMPTY DATASET
# =====================================================

def test_empty_dataset(tmp_path):

    result = detect_cv_task(tmp_path)

    assert result["task"] is None
    assert result["dataset_summary"]["total_media_files"] == 0
    assert result["requires_user_confirmation"] is True

    print("\nEMPTY DATASET TEST PASSED")


# =====================================================
# TEST 8: USER-FRIENDLY RECOMMENDATION
# =====================================================

def test_task_recommendation(tmp_path):

    create_image(tmp_path / "train" / "cats" / "cat1.jpg")
    create_image(tmp_path / "train" / "dogs" / "dog1.jpg")

    result = get_task_recommendation(tmp_path)

    assert result["task"] == "image_classification"
    assert result["task_display_name"] == "Image Classification"
    assert "Detected task" in result["message"]

    print("\nTASK RECOMMENDATION TEST PASSED")


# =====================================================
# TEST 9: INVALID DATASET PATH
# =====================================================

def test_invalid_dataset_path(tmp_path):

    invalid_path = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError):
        detect_cv_task(invalid_path)

    print("\nINVALID PATH TEST PASSED")