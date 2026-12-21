
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.augmentation import CVAugmentor


@pytest.fixture
def sample_image(tmp_path):
    path = tmp_path / "sample.jpg"
    Image.new("RGB", (320, 200), "white").save(path)
    return path


def test_horizontal_flip(sample_image):
    augmentor = CVAugmentor(seed=42)

    result = augmentor.augment_image(
        sample_image,
        operations=["horizontal_flip"]
    )

    assert result.size == (320, 200)


def test_rotation_changes_dimensions(sample_image):
    augmentor = CVAugmentor(seed=42)

    result = augmentor.augment_image(
        sample_image,
        operations=["rotate_90"]
    )

    assert result.size == (200, 320)


def test_image_saved(sample_image, tmp_path):
    augmentor = CVAugmentor()

    output = tmp_path / "output" / "augmented.jpg"

    result = augmentor.augment_image(
        sample_image,
        output_path=output,
        operations=["brightness"]
    )

    assert output.exists()
    assert result["output_size"] == (320, 200)


def test_invalid_operation(sample_image):
    augmentor = CVAugmentor()

    with pytest.raises(ValueError):
        augmentor.augment_image(
            sample_image,
            operations=["invalid_operation"]
        )


def test_horizontal_flip_bbox():
    label = "0 0.2 0.3 0.1 0.2"

    result = CVAugmentor.transform_yolo_label(
        label,
        ["horizontal_flip"]
    )

    values = result.split()

    assert float(values[1]) == pytest.approx(0.8)
    assert float(values[2]) == pytest.approx(0.3)


def test_rotate_90_bbox():
    label = "0 0.2 0.3 0.1 0.2"

    result = CVAugmentor.transform_yolo_label(
        label,
        ["rotate_90"]
    )

    values = result.split()

    assert float(values[1]) == pytest.approx(0.7)
    assert float(values[2]) == pytest.approx(0.2)
    assert float(values[3]) == pytest.approx(0.2)
    assert float(values[4]) == pytest.approx(0.1)


def test_segmentation_polygon_flip():
    label = "0 0.1 0.2 0.8 0.2 0.5 0.9"

    result = CVAugmentor.transform_yolo_label(
        label,
        ["horizontal_flip"]
    )

    values = [float(x) for x in result.split()[1:]]

    assert values == pytest.approx([
        0.9, 0.2,
        0.2, 0.2,
        0.5, 0.9
    ])


def test_dataset_augmentation(sample_image, tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    Image.open(sample_image).save(dataset / "image.jpg")

    output = tmp_path / "augmented"

    augmentor = CVAugmentor(seed=42)

    result = augmentor.augment_dataset(
        dataset,
        output,
        augmentations_per_image=2,
        operations=["horizontal_flip", "brightness"]
    )

    assert result["total_source_images"] == 1
    assert result["generated_images"] == 3
    assert (output / "images").exists()


def test_dataset_with_yolo_labels(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "labels" / "train").mkdir(parents=True)

    image_path = dataset / "images" / "train" / "cat.jpg"
    Image.new("RGB", (320, 200), "white").save(image_path)

    label_path = dataset / "labels" / "train" / "cat.txt"
    label_path.write_text("0 0.2 0.3 0.1 0.2", encoding="utf-8")

    output = tmp_path / "output"

    augmentor = CVAugmentor(seed=42)

    result = augmentor.augment_dataset(
        dataset,
        output,
        augmentations_per_image=1,
        operations=["horizontal_flip"]
    )

    assert result["generated_images"] == 2
    assert result["generated_labels"] == 2

    augmented_label = (
        output / "labels" / "train" / "cat_aug_1.txt"
    )

    assert augmented_label.exists()

    values = augmented_label.read_text().split()

    assert float(values[1]) == pytest.approx(0.8)


def test_variable_image_dimensions(tmp_path):
    augmentor = CVAugmentor()

    for size in [(100, 100), (1920, 1080), (400, 800)]:
        image_path = tmp_path / f"{size[0]}x{size[1]}.jpg"
        Image.new("RGB", size, "white").save(image_path)

        result = augmentor.augment_image(
            image_path,
            operations=["horizontal_flip"]
        )

        assert result.size == size
