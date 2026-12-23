
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.annotation_review_manager import (
    AnnotationReviewManager
)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"

    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split

        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        Image.new("RGB", (100, 100)).save(
            image_dir / "sample.jpg"
        )

        (label_dir / "sample.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8"
        )

    return root


def test_list_images(dataset):
    manager = AnnotationReviewManager(
        dataset,
        ["person"]
    )

    images = manager.list_images()

    assert len(images) == 3
    assert all(not item["reviewed"] for item in images)


def test_load_annotations(dataset):
    manager = AnnotationReviewManager(
        dataset,
        ["person"]
    )

    result = manager.load_image(
        "images/train/sample.jpg"
    )

    assert len(result["annotations"]) == 1
    assert result["annotations"][0]["class_id"] == 0


def test_add_bbox_and_save(dataset):
    manager = AnnotationReviewManager(
        dataset,
        ["person"]
    )

    manager.load_image("images/train/sample.jpg")

    manager.add_bbox(0, 0.3, 0.3, 0.2, 0.2)

    result = manager.save_annotations()

    assert result["success"]
    assert result["reviewed"] is True


def test_update_annotation(dataset):
    manager = AnnotationReviewManager(
        dataset,
        ["person"]
    )

    manager.load_image("images/train/sample.jpg")

    updated = manager.update_annotation(
        0,
        coordinates=[0.5, 0.5, 0.2, 0.2]
    )

    assert updated["coordinates"][2] == 0.2


def test_delete_annotation(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    manager.load_image("images/train/sample.jpg")
    manager.delete_annotation(0)

    assert manager.get_current_annotations() == []


def test_review_status(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    manager.mark_reviewed("images/train/sample.jpg")

    summary = manager.get_review_summary()

    assert summary["reviewed_images"] == 1
    assert summary["unreviewed_images"] == 2


def test_review_status_persists(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    manager.mark_reviewed("images/train/sample.jpg")

    second_manager = AnnotationReviewManager(
        dataset,
        ["person"]
    )

    assert second_manager.get_review_summary()["reviewed_images"] == 1


def test_invalid_bbox_rejected(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    manager.load_image("images/train/sample.jpg")

    with pytest.raises(ValueError):
        manager.add_bbox(0, 0.5, 0.5, 2.0, 0.2)


def test_path_traversal_rejected(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    with pytest.raises(ValueError):
        manager.load_image("../../outside.jpg")


def test_missing_image_rejected(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    with pytest.raises(FileNotFoundError):
        manager.load_image("images/train/missing.jpg")


def test_unreviewed_images(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    manager.mark_reviewed("images/train/sample.jpg")

    remaining = manager.get_unreviewed_images()

    assert len(remaining) == 2
    assert all(not item["reviewed"] for item in remaining)


def test_reset_review_status(dataset):
    manager = AnnotationReviewManager(dataset, ["person"])

    manager.mark_reviewed("images/train/sample.jpg")
    manager.reset_review_status("images/train/sample.jpg")

    assert manager.get_review_summary()["reviewed_images"] == 0
