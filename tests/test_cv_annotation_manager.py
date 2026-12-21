
from pathlib import Path

import pytest

from cv_engine.annotation_manager import AnnotationManager


def test_add_bounding_box():
    manager = AnnotationManager()

    index = manager.add_bbox(
        class_id=0,
        x_center=0.5,
        y_center=0.5,
        width=0.4,
        height=0.3
    )

    assert index == 0
    assert len(manager.annotations) == 1
    assert manager.annotations[0]["type"] == "bbox"


def test_add_polygon():
    manager = AnnotationManager()

    manager.add_polygon(
        class_id=1,
        points=[
            (0.1, 0.1),
            (0.8, 0.1),
            (0.5, 0.8)
        ]
    )

    assert len(manager.annotations) == 1
    assert manager.annotations[0]["type"] == "polygon"


def test_invalid_bounding_box():
    manager = AnnotationManager()

    with pytest.raises(ValueError):
        manager.add_bbox(0, 0.5, 0.5, 1.5, 0.5)


def test_invalid_polygon():
    manager = AnnotationManager()

    with pytest.raises(ValueError):
        manager.add_polygon(0, [(0.1, 0.1), (0.5, 0.5)])


def test_update_annotation():
    manager = AnnotationManager()

    manager.add_bbox(0, 0.5, 0.5, 0.4, 0.4)

    manager.update_annotation(
        0,
        class_id=1,
        coordinates=[0.4, 0.4, 0.2, 0.2]
    )

    annotation = manager.get_annotation(0)

    assert annotation["class_id"] == 1
    assert annotation["coordinates"] == [0.4, 0.4, 0.2, 0.2]


def test_delete_annotation():
    manager = AnnotationManager()

    manager.add_bbox(0, 0.5, 0.5, 0.2, 0.2)
    manager.delete_annotation(0)

    assert len(manager.annotations) == 0


def test_annotation_validation():
    manager = AnnotationManager()

    manager.add_bbox(0, 0.5, 0.5, 0.4, 0.4)
    manager.add_polygon(
        1,
        [(0.1, 0.1), (0.8, 0.1), (0.5, 0.8)]
    )

    report = manager.validate_annotations(class_count=2)

    assert report["valid"] is True
    assert report["total_annotations"] == 2
    assert report["bbox_count"] == 1
    assert report["polygon_count"] == 1


def test_save_and_load_yolo_annotations(tmp_path):
    manager = AnnotationManager()

    manager.add_bbox(0, 0.5, 0.5, 0.4, 0.4)
    manager.add_polygon(
        1,
        [(0.1, 0.1), (0.8, 0.1), (0.5, 0.8)]
    )

    label_path = tmp_path / "labels" / "image1.txt"

    result = manager.save_yolo_annotations(
        label_path,
        class_count=2
    )

    assert result["success"] is True
    assert label_path.exists()
    assert result["annotations_saved"] == 2

    new_manager = AnnotationManager()
    loaded = new_manager.load_yolo_annotations(label_path)

    assert len(loaded) == 2
    assert loaded[0]["type"] == "bbox"
    assert loaded[1]["type"] == "polygon"


def test_load_invalid_yolo_file(tmp_path):
    label_path = tmp_path / "invalid.txt"
    label_path.write_text("0 0.5 0.5 0.4\n", encoding="utf-8")

    manager = AnnotationManager()

    with pytest.raises(ValueError):
        manager.load_yolo_annotations(label_path)


def test_annotation_summary():
    manager = AnnotationManager()

    manager.add_bbox(0, 0.5, 0.5, 0.2, 0.2)
    manager.add_bbox(0, 0.4, 0.4, 0.2, 0.2)
    manager.add_polygon(
        1,
        [(0.1, 0.1), (0.8, 0.1), (0.5, 0.8)]
    )

    summary = manager.get_summary()

    assert summary["total_annotations"] == 3
    assert summary["bounding_boxes"] == 2
    assert summary["polygons"] == 1
    assert summary["class_distribution"] == {0: 2, 1: 1}


def test_save_rejects_invalid_class_id(tmp_path):
    manager = AnnotationManager()
    manager.add_bbox(2, 0.5, 0.5, 0.2, 0.2)

    with pytest.raises(ValueError):
        manager.save_yolo_annotations(
            tmp_path / "labels.txt",
            class_count=2
        )
