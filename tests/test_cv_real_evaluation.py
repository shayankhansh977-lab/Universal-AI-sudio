
from pathlib import Path
import json

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline
from cv_engine.model_trainer import CVModelTrainer
from cv_engine.prediction_engine import CVPredictionEngine
from cv_engine.model_evaluator import CVModelEvaluator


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


def test_real_trained_model_classification_evaluation(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("sklearn")

    dataset = create_dataset(tmp_path / "dataset")

    pipeline = CVPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(64, 64),
    )

    # Prepare the actual dataset.
    pipeline.load_dataset_directory(str(dataset))
    pipeline.analyze()
    pipeline.validate()
    pipeline.detect_task()
    pipeline.preprocess()
    pipeline.split(task="image_classification")
    pipeline.select_model(task="image_classification")

    # Perform actual CPU training.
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

    assert checkpoint_path.is_file()

    # Load the trained checkpoint.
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

    assert len(class_names) == 2

    # Reconstruct the exact trained model architecture.
    model = CVModelTrainer._build_classification_model(
        model_name="mobilenet_v3_small",
        num_classes=len(class_names),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Predict every image in the real validation dataset.
    predictor = CVPredictionEngine(device="cpu")

    y_true = []
    y_pred = []

    validation_dir = dataset / "val"

    for class_name in class_names:
        class_dir = validation_dir / class_name

        assert class_dir.is_dir()

        image_files = sorted(
            path
            for path in class_dir.iterdir()
            if path.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }
        )

        assert image_files, f"No validation images found for {class_name}"

        for image_path in image_files:
            result = predictor.predict_classification(
                image=image_path,
                model=model,
                image_size=64,
                class_names=class_names,
                top_k=1,
            )

            assert result["success"] is True
            assert result["task"] == "classification"
            assert result["predicted_class"] in class_names
            assert 0 <= result["confidence"] <= 1

            # Convert class names into numeric class IDs.
            true_label = class_to_idx[class_name]
            predicted_label = class_to_idx[result["predicted_class"]]

            y_true.append(true_label)
            y_pred.append(predicted_label)

    # Verify that every validation image was evaluated.
    assert len(y_true) == 4
    assert len(y_pred) == 4

    # Evaluate actual predictions.
    evaluator = CVModelEvaluator(
        output_dir=tmp_path / "evaluation_reports"
    )

    evaluation = evaluator.evaluate_classification(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        save_report=True,
    )

    # Verify evaluation status.
    assert evaluation["task"] == "image_classification"
    assert evaluation["status"] == "completed"
    assert evaluator.status == "completed"

    # Verify classification metrics.
    assert evaluation["samples"] == 4

    for metric in [
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ]:
        assert metric in evaluation
        assert 0 <= evaluation[metric] <= 1

    # Verify confusion matrix.
    matrix = evaluation["confusion_matrix"]

    assert len(matrix) == len(class_names)

    for row in matrix:
        assert len(row) == len(class_names)

    assert sum(sum(row) for row in matrix) == 4

    # Verify per-class metrics.
    per_class = evaluation["per_class_metrics"]

    assert set(per_class.keys()) == set(class_names)

    for class_name in class_names:
        metrics = per_class[class_name]

        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1_score"] <= 1
        assert metrics["support"] >= 0

    # Verify classification report.
    report = evaluation["classification_report"]

    for class_name in class_names:
        assert class_name in report

    # Verify exported JSON report.
    report_path = Path(evaluation["report_path"])

    assert report_path.is_file()

    with report_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["status"] == "completed"
    assert saved_report["samples"] == 4
    assert saved_report["accuracy"] == evaluation["accuracy"]
    assert saved_report["confusion_matrix"] == matrix
