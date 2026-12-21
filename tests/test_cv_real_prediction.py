
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline
from cv_engine.model_trainer import CVModelTrainer
from cv_engine.prediction_engine import CVPredictionEngine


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


def test_real_trained_model_image_prediction(tmp_path):
    torch = pytest.importorskip("torch")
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

    pipeline.select_model(task="image_classification")

    training_result = pipeline.train_model(
        model_name="mobilenet_v3_small",
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        image_size=64,
        pretrained=False,
        workers=0,
    )

    assert training_result["status"] == "completed"

    checkpoint_path = Path(
        training_result["best_model_path"]
    )

    assert checkpoint_path.exists()

    # Load the actual trained checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    class_to_idx = checkpoint["class_to_idx"]

    class_names = [
        name
        for name, index in sorted(
            class_to_idx.items(),
            key=lambda item: item[1],
        )
    ]

    # Reconstruct the trained model architecture.
    model = CVModelTrainer._build_classification_model(
        model_name="mobilenet_v3_small",
        num_classes=len(class_names),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load a new image for prediction.
    test_image = (
        dataset / "val" / "cats" / "image_0.png"
    )

    assert test_image.exists()

    predictor = CVPredictionEngine(device="cpu")

    result = predictor.predict_classification(
        image=test_image,
        model=model,
        image_size=64,
        class_names=class_names,
        top_k=2,
    )

    assert result["success"] is True
    assert result["task"] == "classification"

    assert result["predicted_class"] in class_names
    assert 0 <= result["confidence"] <= 1

    assert len(result["predictions"]) == 2

    for prediction in result["predictions"]:
        assert prediction["label"] in class_names
        assert 0 <= prediction["confidence"] <= 1
