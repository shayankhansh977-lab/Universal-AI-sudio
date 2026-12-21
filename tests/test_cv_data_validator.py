
import tempfile
from pathlib import Path

from PIL import Image

from cv_engine.data_validator import (
    detect_dataset_format,
    validate_yolo_annotation,
    validate_yolo_dataset,
    validate_classification_dataset,
    find_duplicate_files,
    validate_dataset
)


def create_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), "blue").save(path)


def test_dataset_format_detection():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        (root / "images").mkdir()
        (root / "labels").mkdir()

        assert detect_dataset_format(root) == "yolo_detection"

        print("DATASET FORMAT DETECTION SUCCESS")


def test_valid_yolo_annotation():

    with tempfile.TemporaryDirectory() as temp:

        label = Path(temp) / "image.txt"

        label.write_text(
            "0 0.5 0.5 0.4 0.4\n"
        )

        result = validate_yolo_annotation(label)

        assert result["valid"] is True

        print("VALID YOLO ANNOTATION SUCCESS")


def test_invalid_yolo_annotation():

    with tempfile.TemporaryDirectory() as temp:

        label = Path(temp) / "image.txt"

        label.write_text(
            "0 1.5 0.5 0.4 0.4\n"
        )

        result = validate_yolo_annotation(label)

        assert result["valid"] is False
        assert len(result["errors"]) > 0

        print("INVALID YOLO ANNOTATION DETECTION SUCCESS")


def test_missing_yolo_labels():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        create_image(root / "images" / "train" / "cat.jpg")

        (root / "labels" / "train").mkdir(parents=True)

        result = validate_yolo_dataset(root)

        assert result["valid"] is False
        assert len(result["missing_labels"]) == 1

        print("MISSING YOLO LABEL DETECTION SUCCESS")


def test_classification_dataset():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        create_image(root / "train" / "cats" / "cat1.png")
        create_image(root / "train" / "dogs" / "dog1.png")

        create_image(root / "val" / "cats" / "cat2.png")
        create_image(root / "val" / "dogs" / "dog2.png")

        result = validate_classification_dataset(root)

        assert result["valid"] is True
        assert result["number_of_classes"] == 2

        print("CLASSIFICATION DATASET VALIDATION SUCCESS")


def test_duplicate_files():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        image1 = root / "image1.png"
        image2 = root / "image2.png"

        create_image(image1)
        image2.write_bytes(image1.read_bytes())

        duplicates = find_duplicate_files(root)

        assert len(duplicates) == 1
        assert duplicates[0]["count"] == 2

        print("DUPLICATE FILE DETECTION SUCCESS")


def test_complete_validation():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        create_image(root / "train" / "cats" / "cat.png")
        create_image(root / "train" / "dogs" / "dog.png")

        report = validate_dataset(root)

        assert report["detected_format"] == "image_classification"
        assert "readiness" in report
        assert 0 <= report["readiness"]["score"] <= 100

        print("COMPLETE DATASET VALIDATION SUCCESS")


if __name__ == "__main__":

    test_dataset_format_detection()
    test_valid_yolo_annotation()
    test_invalid_yolo_annotation()
    test_missing_yolo_labels()
    test_classification_dataset()
    test_duplicate_files()
    test_complete_validation()

    print("\nALL DATA VALIDATOR TESTS PASSED")
