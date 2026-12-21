
import json
import tempfile
from pathlib import Path

from PIL import Image

from cv_engine.dataset_analyzer import (
    analyze_image,
    find_duplicate_images,
    analyze_dataset,
    save_analysis_report
)


def test_image_analysis():

    with tempfile.TemporaryDirectory() as temp:

        image_path = Path(temp) / "test.png"

        Image.new("RGB", (200, 100)).save(image_path)

        result = analyze_image(image_path)

        assert result["valid"] is True
        assert result["width"] == 200
        assert result["height"] == 100
        assert result["color_mode"] == "RGB"

        print("IMAGE ANALYSIS SUCCESS")


def test_duplicate_detection():

    with tempfile.TemporaryDirectory() as temp:

        folder = Path(temp)

        image1 = folder / "image1.png"
        image2 = folder / "image2.png"

        Image.new("RGB", (100, 100), "red").save(image1)

        image2.write_bytes(image1.read_bytes())

        duplicates = find_duplicate_images([
            image1,
            image2
        ])

        assert len(duplicates) == 1
        assert duplicates[0]["count"] == 2

        print("DUPLICATE DETECTION SUCCESS")


def test_dataset_analysis():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        class_folder = root / "cats"
        class_folder.mkdir()

        Image.new("RGB", (100, 100)).save(
            class_folder / "cat1.png"
        )

        Image.new("RGB", (200, 150)).save(
            class_folder / "cat2.png"
        )

        report = analyze_dataset(root)

        assert report["summary"]["total_images"] == 2
        assert report["summary"]["valid_images"] == 2
        assert report["class_distribution"]["cats"] == 2

        print("DATASET ANALYSIS SUCCESS")


def test_invalid_image_detection():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        bad_image = root / "corrupted.png"
        bad_image.write_text("This is not an image")

        result = analyze_image(bad_image)

        assert result["valid"] is False

        print("INVALID IMAGE DETECTION SUCCESS")


def test_report_export():

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        Image.new("RGB", (100, 100)).save(
            root / "image.png"
        )

        report = analyze_dataset(root)

        output = root / "report.json"

        saved_path = save_analysis_report(
            report,
            output
        )

        assert Path(saved_path).exists()

        with open(saved_path, encoding="utf-8") as file:
            loaded = json.load(file)

        assert loaded["summary"]["total_images"] == 1

        print("REPORT EXPORT SUCCESS")


if __name__ == "__main__":

    test_image_analysis()
    test_duplicate_detection()
    test_dataset_analysis()
    test_invalid_image_detection()
    test_report_export()

    print("\nALL DATASET ANALYZER TESTS PASSED")
