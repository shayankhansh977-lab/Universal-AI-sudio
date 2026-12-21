
import pytest
from pathlib import Path

from PIL import Image

from cv_engine.model_trainer import CVModelTrainer


@pytest.fixture
def trainer(tmp_path):
    return CVModelTrainer(output_dir=tmp_path / "outputs")


def test_valid_classification_task():
    assert (
        CVModelTrainer._validate_task("classification")
        == "image_classification"
    )


def test_valid_detection_task():
    assert (
        CVModelTrainer._validate_task("object detection")
        == "object_detection"
    )


def test_invalid_task():
    with pytest.raises(ValueError):
        CVModelTrainer._validate_task("segmentation")


def test_invalid_epochs(trainer):
    with pytest.raises(ValueError):
        trainer.train_classification(
            "dataset",
            epochs=0
        )


def test_invalid_batch_size(trainer):
    with pytest.raises(ValueError):
        trainer.train_classification(
            "dataset",
            batch_size=0
        )


def test_invalid_learning_rate(trainer):
    with pytest.raises(ValueError):
        trainer.train_classification(
            "dataset",
            learning_rate=-0.1
        )


def test_invalid_device():
    with pytest.raises(ValueError):
        CVModelTrainer._validate_device("unknown")


def test_invalid_classification_model(trainer, tmp_path):
    dataset = tmp_path / "dataset"

    with pytest.raises(ValueError):
        trainer.train_classification(
            dataset_path=dataset,
            model_name="unknown_model"
        )


def test_missing_classification_dataset(tmp_path):
    with pytest.raises(ValueError):
        CVModelTrainer._validate_classification_dataset(
            tmp_path / "missing"
        )


def test_classification_dataset_validation(tmp_path):
    dataset = tmp_path / "dataset"

    for split in ["train", "val"]:
        for class_name in ["cat", "dog"]:
            folder = dataset / split / class_name
            folder.mkdir(parents=True)

            Image.new(
                "RGB",
                (320, 200),
                "white"
            ).save(folder / "sample.jpg")

    result = CVModelTrainer._validate_classification_dataset(
        dataset
    )

    assert result["num_classes"] == 2
    assert result["train_images"] == 2
    assert result["val_images"] == 2


def test_missing_validation_folder(tmp_path):
    dataset = tmp_path / "dataset"

    (dataset / "train" / "cat").mkdir(parents=True)
    (dataset / "train" / "dog").mkdir(parents=True)

    with pytest.raises(ValueError):
        CVModelTrainer._validate_classification_dataset(
            dataset
        )


def test_train_and_val_classes_must_match(tmp_path):
    dataset = tmp_path / "dataset"

    (dataset / "train" / "cat").mkdir(parents=True)
    (dataset / "train" / "dog").mkdir(parents=True)

    (dataset / "val" / "cat").mkdir(parents=True)
    (dataset / "val" / "bird").mkdir(parents=True)

    with pytest.raises(ValueError):
        CVModelTrainer._validate_classification_dataset(
            dataset
        )


def test_missing_detection_yaml(tmp_path):
    with pytest.raises(ValueError):
        CVModelTrainer._validate_detection_yaml(
            tmp_path / "missing.yaml"
        )


def test_invalid_detection_model(trainer):
    with pytest.raises(ValueError):
        trainer.train_detection(
            data_yaml="dataset.yaml",
            model_name="unknown_model"
        )


def test_trainer_initialization(trainer):
    assert trainer.training_status == "idle"
    assert trainer.output_dir.exists()


def test_invalid_worker_count(trainer):
    with pytest.raises(ValueError):
        trainer.train_classification(
            dataset_path="dataset",
            num_workers=-1
        )


def test_detection_yaml_validation(tmp_path):
    pytest.importorskip("yaml")

    yaml_path = tmp_path / "dataset.yaml"

    yaml_path.write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: cat\n"
        "  1: dog\n",
        encoding="utf-8"
    )

    result = CVModelTrainer._validate_detection_yaml(
        yaml_path
    )

    assert result["num_classes"] == 2
