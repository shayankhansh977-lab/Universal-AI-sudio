
from pathlib import Path
import json

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline
from cv_engine.model_trainer import CVModelTrainer
from cv_engine.prediction_engine import CVPredictionEngine
from cv_engine.model_exporter import CVModelExporter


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


def test_real_model_export_verify_and_prediction(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    dataset = create_dataset(tmp_path / "dataset")

    pipeline = CVPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(64, 64),
    )

    # Prepare dataset.
    pipeline.load_dataset_directory(str(dataset))
    pipeline.analyze()
    pipeline.validate()
    pipeline.detect_task()
    pipeline.preprocess()
    pipeline.split(task="image_classification")
    pipeline.select_model(task="image_classification")

    # Train actual model.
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

    original_checkpoint = Path(
        training_result["best_model_path"]
    )

    assert original_checkpoint.is_file()

    # Read class names from actual checkpoint.
    checkpoint = torch.load(
        original_checkpoint,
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

    # Export the trained model.
    exporter = CVModelExporter(
        output_dir=tmp_path / "exports"
    )

    export_result = exporter.export_best_model(
        training_result=training_result,
        model_name="cats_dogs_classifier",
        task="image_classification",
        framework="pytorch",
        metrics={
            "training_status": training_result["status"],
            "epochs_completed": training_result["epochs_completed"],
        },
        model_config={
            "architecture": "mobilenet_v3_small",
            "image_size": 64,
            "pretrained": False,
        },
        class_names=class_names,
        description="Real trained cats and dogs image classifier.",
        version="1.0.0",
    )

    assert export_result["success"] is True

    exported_model = Path(export_result["model_path"])
    metadata_path = Path(export_result["metadata_path"])

    assert exported_model.is_file()
    assert exported_model.stat().st_size > 0
    assert metadata_path.is_file()

    # Verify metadata.
    metadata = exporter.load_metadata(
        export_result["export_dir"]
    )

    assert metadata["model_name"] == "cats_dogs_classifier"
    assert metadata["task"] == "classification"
    assert metadata["framework"] == "pytorch"
    assert metadata["class_names"] == class_names
    assert metadata["model_config"]["architecture"] == "mobilenet_v3_small"

    # Verify checksum and exported artifact.
    verification = exporter.verify_export(
        export_result["export_dir"]
    )

    assert verification["valid"] is True
    assert verification["errors"] == []
    assert verification["checksum_verified"] is True

    assert verification["model_size_bytes"] == exported_model.stat().st_size

    # Load exported checkpoint, not original checkpoint.
    exported_checkpoint = torch.load(
        exported_model,
        map_location="cpu",
        weights_only=False,
    )

    model = CVModelTrainer._build_classification_model(
        model_name="mobilenet_v3_small",
        num_classes=len(class_names),
        pretrained=False,
    )

    model.load_state_dict(
        exported_checkpoint["model_state_dict"]
    )

    model.eval()

    # Perform prediction using exported model.
    test_image = (
        dataset / "val" / "cats" / "image_0.png"
    )

    predictor = CVPredictionEngine(device="cpu")

    prediction = predictor.predict_classification(
        image=test_image,
        model=model,
        image_size=64,
        class_names=class_names,
        top_k=2,
    )

    assert prediction["success"] is True
    assert prediction["task"] == "classification"
    assert prediction["predicted_class"] in class_names
    assert 0 <= prediction["confidence"] <= 1

    # Verify export summary.
    summary = exporter.get_export_summary()

    assert summary["total_exports"] == 1
    assert summary["valid_exports"] == 1
    assert summary["invalid_exports"] == 0

    # Verify JSON metadata is readable.
    with metadata_path.open("r", encoding="utf-8") as file:
        saved_metadata = json.load(file)

    assert saved_metadata["model_name"] == "cats_dogs_classifier"
    assert saved_metadata["sha256"] == export_result["checksum"]
