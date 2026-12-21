
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline


def create_dataset(root: Path):
    classes = ["cats", "dogs"]

    for split in ["train", "val"]:
        for class_index, class_name in enumerate(classes):
            class_dir = root / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            image_count = 3 if split == "train" else 2

            for index in range(image_count):
                image = Image.new(
                    "RGB",
                    (96, 96),
                    color=(
                        50 + class_index * 150,
                        70 + index * 30,
                        100 + class_index * 50,
                    ),
                )

                image.save(class_dir / f"image_{index}.png")

    return root


def test_real_classification_model_training(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    dataset = create_dataset(tmp_path / "dataset")

    pipeline = CVPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(64, 64),
    )

    pipeline.load_dataset_directory(str(dataset))

    pipeline.analyze()
    pipeline.validate()
    pipeline.detect_task()

    pipeline.preprocess()
    pipeline.split(task="image_classification")

    selection = pipeline.select_model(
        task="image_classification"
    )

    assert isinstance(selection, dict)
    assert selection.get("success") is not False

    # Real CPU training without downloading pretrained weights.
    result = pipeline.train_model(
        model_name="mobilenet_v3_small",
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        image_size=64,
        pretrained=False,
        workers=0,
    )

    assert isinstance(result, dict)
    assert result.get("success") is not False

    training_result = pipeline.training_result

    assert training_result is not None

    model_path = (
        training_result.get("best_model_path")
        or training_result.get("model_path")
    )

    assert model_path is not None
    assert Path(model_path).exists()
     