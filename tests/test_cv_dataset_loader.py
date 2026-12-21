
import tempfile
from pathlib import Path

from PIL import Image

from cv_engine.dataset_loader import (
    detect_file_type,
    validate_image,
    scan_dataset,
    get_dataset_summary
)


def test_file_detection():

    assert detect_file_type("photo.jpg") == "image"
    assert detect_file_type("video.mp4") == "video"
    assert detect_file_type("dataset.zip") == "archive"
    assert detect_file_type("document.pdf") == "unsupported"

    print("FILE DETECTION SUCCESS")


def test_image_validation():

    with tempfile.TemporaryDirectory() as temp:

        image_path = Path(temp) / "test.png"

        Image.new("RGB", (100, 100)).save(image_path)

        assert validate_image(image_path) is True

        print("IMAGE VALIDATION SUCCESS")


def test_dataset_scanning():

    with tempfile.TemporaryDirectory() as temp:

        folder = Path(temp)

        Image.new("RGB", (100, 100)).save(folder / "image.png")

        (folder / "video.mp4").touch()
        (folder / "data.zip").touch()

        files = scan_dataset(folder)

        assert len(files["images"]) == 1
        assert len(files["videos"]) == 1
        assert len(files["archives"]) == 1

        summary = get_dataset_summary(folder)

        assert summary["total_files"] == 3

        print("DATASET SCANNING SUCCESS")


if __name__ == "__main__":

    test_file_detection()
    test_image_validation()
    test_dataset_scanning()

    print("\nALL DATASET LOADER TESTS PASSED")
