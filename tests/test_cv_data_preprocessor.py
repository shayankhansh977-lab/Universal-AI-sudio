
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.data_preprocessor import CVDataPreprocessor


def create_image(path, size=(200, 100), color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color)
    image.save(path)


def test_image_resize():
    image_path = Path("test_resize.jpg")
    create_image(image_path)

    try:
        processor = CVDataPreprocessor(
            image_size=(640, 640),
            resize_mode="stretch"
        )

        image, metadata = processor.preprocess_image(image_path)

        assert image.size == (640, 640)
        assert metadata["original_width"] == 200
        assert metadata["original_height"] == 100

    finally:
        image_path.unlink(missing_ok=True)


def test_letterbox_resize(tmp_path):
    image_path = tmp_path / "image.jpg"
    create_image(image_path, size=(200, 100))

    processor = CVDataPreprocessor(
        image_size=(640, 640),
        resize_mode="letterbox"
    )

    image, metadata = processor.preprocess_image(image_path)

    assert image.size == (640, 640)
    assert metadata["pad_top"] == 160
    assert metadata["pad_left"] == 0


def test_grayscale_conversion(tmp_path):
    image_path = tmp_path / "image.jpg"
    create_image(image_path)

    processor = CVDataPreprocessor(color_mode="GRAYSCALE")

    image, _ = processor.preprocess_image(image_path)

    assert image.mode == "L"


def test_image_normalization():
    processor = CVDataPreprocessor()

    image = Image.new("RGB", (10, 10), color=(255, 128, 0))

    normalized = processor.normalize_image(image)

    assert normalized.dtype.name == "float32"
    assert normalized.min() >= 0
    assert normalized.max() <= 1
    assert normalized[0, 0, 0] == 1.0


def test_yolo_bbox_letterbox_transform(tmp_path):
    label_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"

    label_path.write_text(
        "0 0.5 0.5 0.4 0.4\n",
        encoding="utf-8"
    )

    result = CVDataPreprocessor.transform_yolo_label(
        label_path=label_path,
        output_path=output_path,
        original_size=(200, 100),
        target_size=(640, 640),
        resize_mode="letterbox",
        pad_left=0,
        pad_top=160
    )

    values = output_path.read_text().strip().split()

    assert result["success"] is True
    assert result["annotations_saved"] == 1
    assert float(values[1]) == pytest.approx(0.5)
    assert float(values[2]) == pytest.approx(0.5)
    assert float(values[3]) == pytest.approx(0.4)
    assert float(values[4]) == pytest.approx(0.2)


def test_yolo_polygon_transform(tmp_path):
    label_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"

    label_path.write_text(
        "1 0.1 0.1 0.8 0.1 0.5 0.8\n",
        encoding="utf-8"
    )

    result = CVDataPreprocessor.transform_yolo_label(
        label_path,
        output_path,
        original_size=(200, 100),
        target_size=(640, 640),
        resize_mode="letterbox",
        pad_top=160
    )

    values = output_path.read_text().strip().split()

    assert result["success"] is True
    assert result["annotations_saved"] == 1
    assert len(values) == 7

    # First point: x=0.1, y=0.3
    assert float(values[1]) == pytest.approx(0.1)
    assert float(values[2]) == pytest.approx(0.3)

    # Second point: x=0.8, y=0.3
    assert float(values[3]) == pytest.approx(0.8)
    assert float(values[4]) == pytest.approx(0.3)

    # Third point: x=0.5, y=0.65
    assert float(values[5]) == pytest.approx(0.5)
    assert float(values[6]) == pytest.approx(0.65)


def test_invalid_yolo_label(tmp_path):
    label_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"

    label_path.write_text(
        "0 0.5 0.5 0.4\n",
        encoding="utf-8"
    )

    result = CVDataPreprocessor.transform_yolo_label(
        label_path,
        output_path,
        original_size=(200, 100),
        target_size=(640, 640)
    )

    assert result["success"] is False
    assert result["invalid_annotations"] == 1


def test_preprocess_dataset(tmp_path):
    dataset = tmp_path / "dataset"
    output = tmp_path / "processed"

    create_image(dataset / "train" / "image1.jpg")
    create_image(dataset / "val" / "image2.png")

    processor = CVDataPreprocessor(
        image_size=(320, 320)
    )

    result = processor.preprocess_dataset(dataset, output)

    assert result["total_images"] == 2
    assert result["processed_images"] == 2
    assert result["failed_images"] == 0

    assert (output / "train" / "image1.jpg").exists()
    assert (output / "val" / "image2.jpg").exists()


def test_preprocess_dataset_with_labels(tmp_path):
    dataset = tmp_path / "dataset"
    labels = tmp_path / "labels"
    output = tmp_path / "processed"

    create_image(dataset / "train" / "image1.jpg")

    label_path = labels / "train" / "image1.txt"
    label_path.parent.mkdir(parents=True, exist_ok=True)

    label_path.write_text(
        "0 0.5 0.5 0.4 0.4\n",
        encoding="utf-8"
    )

    processor = CVDataPreprocessor(
        image_size=(640, 640),
        resize_mode="letterbox"
    )

    result = processor.preprocess_dataset(
        dataset,
        output,
        labels_dir=labels
    )

    assert result["processed_images"] == 1
    assert result["total_labels"] == 1
    assert result["invalid_labels"] == 0
    assert (output / "train" / "image1.txt").exists()


def test_dataset_split(tmp_path):
    dataset = tmp_path / "dataset"
    output = tmp_path / "split"

    for index in range(10):
        create_image(dataset / "class_a" / f"image{index}.jpg")

    result = CVDataPreprocessor.split_dataset(
        dataset,
        output,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )

    assert result["total_images"] == 10
    assert result["train_images"] == 7
    assert result["val_images"] == 2
    assert result["test_images"] == 1


def test_invalid_image_size():
    with pytest.raises(ValueError):
        CVDataPreprocessor(image_size=(0, 640))


def test_invalid_split_ratio(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    with pytest.raises(ValueError):
        CVDataPreprocessor.split_dataset(
            dataset,
            tmp_path / "output",
            train_ratio=0.6,
            val_ratio=0.3,
            test_ratio=0.3
        )


def test_empty_dataset(tmp_path):
    dataset = tmp_path / "empty"
    dataset.mkdir()

    processor = CVDataPreprocessor()

    with pytest.raises(ValueError):
        processor.preprocess_dataset(
            dataset,
            tmp_path / "output"
        )
