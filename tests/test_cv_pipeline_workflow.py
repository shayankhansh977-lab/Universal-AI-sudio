
from pathlib import Path

import pytest
from PIL import Image

from cv_engine.integration import CVPipeline


def create_classification_dataset(root: Path):
    """Create a real image classification dataset."""

    classes = ["cats", "dogs"]
    splits = ["train", "val", "test"]

    for split_index, split in enumerate(splits):
        for class_index, class_name in enumerate(classes):

            class_dir = root / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            for image_index in range(3):
                image = Image.new(
                    "RGB",
                    (96, 72),
                    color=(
                        50 + class_index * 150,
                        40 + split_index * 50,
                        80 + image_index * 30,
                    ),
                )

                image.save(
                    class_dir / f"{class_name}_{image_index}.png"
                )

    return root


@pytest.fixture
def pipeline_with_dataset(tmp_path):
    source_dir = create_classification_dataset(
        tmp_path / "source_dataset"
    )

    pipeline = CVPipeline(
        work_dir=tmp_path / "pipeline",
        device="cpu",
        image_size=(64, 64),
    )

    pipeline.load_dataset_directory(str(source_dir))

    return pipeline


def test_real_classification_dataset_loading(pipeline_with_dataset):
    pipeline = pipeline_with_dataset

    assert pipeline.dataset_path is not None
    assert Path(pipeline.dataset_path).exists()


def test_real_classification_dataset_analysis(pipeline_with_dataset):
    pipeline = pipeline_with_dataset

    result = pipeline.analyze()

    assert isinstance(result, dict)
    assert "analysis" in result

    analysis = result["analysis"]

    assert "summary" in analysis
    assert analysis["summary"]["total_images"] == 18


def test_real_classification_dataset_validation(pipeline_with_dataset):
    pipeline = pipeline_with_dataset

    result = pipeline.validate()

    assert isinstance(result, dict)
    assert "valid" in result
    assert "errors" in result


def test_real_classification_task_detection(pipeline_with_dataset):
    pipeline = pipeline_with_dataset

    result = pipeline.detect_task()

    assert isinstance(result, dict)
    assert result.get("task") == "image_classification"


def test_real_classification_preprocessing(pipeline_with_dataset):
    pipeline = pipeline_with_dataset

    result = pipeline.preprocess()

    assert isinstance(result, dict)
    assert result.get("success") is not False

    output_dir = Path(pipeline.preprocessing_result["output_dir"])

    assert output_dir.exists()


def test_existing_classification_splits_are_preserved(
    pipeline_with_dataset,
):
    pipeline = pipeline_with_dataset

    pipeline.preprocess()

    result = pipeline.split(task="image_classification")

    assert isinstance(result, dict)
    assert result.get("success") is not False

    training_dir = Path(result["dataset_dir"])

    assert (training_dir / "train").is_dir()
    assert (training_dir / "val").is_dir()


def test_training_dataset_ready_after_preprocessing_and_splitting(
    pipeline_with_dataset,
):
    pipeline = pipeline_with_dataset

    pipeline.preprocess()
    pipeline.split(task="image_classification")

    training_dataset = pipeline._get_training_dataset(
        "image_classification"
    )

    assert Path(training_dataset).exists()
    assert (Path(training_dataset) / "train").is_dir()
    assert (Path(training_dataset) / "val").is_dir()


def test_model_selection_after_dataset_preparation(
    pipeline_with_dataset,
):
    pipeline = pipeline_with_dataset

    pipeline.preprocess()
    pipeline.split(task="image_classification")

    result = pipeline.select_model(
        task="image_classification"
    )

    assert isinstance(result, dict)
    assert result.get("success") is not False


def test_pipeline_status_contains_workflow_information(
    pipeline_with_dataset,
):
    pipeline = pipeline_with_dataset

    pipeline.analyze()
    pipeline.validate()
    pipeline.detect_task()

    status = pipeline.get_status()

    assert isinstance(status, dict)
