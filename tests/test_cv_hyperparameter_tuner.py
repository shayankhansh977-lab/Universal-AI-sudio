
import json
import pytest

from cv_engine.hyperparameter_tuner import CVHyperparameterTuner


@pytest.fixture
def tuner(tmp_path):
    return CVHyperparameterTuner(
        output_dir=tmp_path / "tuning"
    )


def test_tuner_initialization(tuner):
    assert tuner.status == "idle"
    assert tuner.output_dir.exists()
    assert tuner.experiment_history == []


def test_valid_classification_task():
    assert (
        CVHyperparameterTuner._validate_task("classification")
        == "image_classification"
    )


def test_valid_detection_task():
    assert (
        CVHyperparameterTuner._validate_task("detection")
        == "object_detection"
    )


def test_invalid_task():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_task("segmentation")


def test_empty_search_space():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_search_space(
            {},
            {"learning_rate"}
        )


def test_unknown_search_parameter():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_search_space(
            {"unknown": [1, 2]},
            {"learning_rate"}
        )


def test_empty_parameter_values():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_search_space(
            {"learning_rate": []},
            {"learning_rate"}
        )


def test_none_parameter_value():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_search_space(
            {"learning_rate": [0.001, None]},
            {"learning_rate"}
        )


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_learning_rates(
            {"learning_rate": [0.001, -0.1]}
        )


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_batch_sizes(
            {"batch_size": [4, 0]}
        )


def test_invalid_image_size():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_image_sizes(
            {"image_size": [224, -1]}
        )


def test_valid_search_space():
    result = CVHyperparameterTuner._validate_search_space(
        {
            "learning_rate": [0.001, 0.0001],
            "batch_size": [4, 8],
        },
        {
            "learning_rate",
            "batch_size",
        },
    )

    assert result["learning_rate"] == [0.001, 0.0001]
    assert result["batch_size"] == [4, 8]


def test_generate_combinations():
    combinations = CVHyperparameterTuner._combinations(
        {
            "learning_rate": [0.001, 0.0001],
            "batch_size": [4, 8],
        },
        max_trials=4,
    )

    assert len(combinations) == 4
    assert combinations[0] == {
        "learning_rate": 0.001,
        "batch_size": 4,
    }


def test_max_trials_limit():
    combinations = CVHyperparameterTuner._combinations(
        {
            "learning_rate": [0.001, 0.0005, 0.0001],
            "batch_size": [4, 8],
        },
        max_trials=3,
    )

    assert len(combinations) == 3


def test_save_results(tuner):
    tuner.status = "completed"
    tuner.experiment_history = [
        {
            "trial": 1,
            "status": "completed",
            "validation_accuracy": 0.90,
        }
    ]

    path = tuner._save_results()

    assert path.exists()

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["status"] == "completed"
    assert data["total_experiments"] == 1


def test_invalid_max_trials(tuner):
    with pytest.raises(ValueError):
        tuner.tune_classification(
            dataset_path="dataset",
            max_trials=0,
        )


def test_invalid_detection_iterations(tuner, tmp_path):
    yaml_file = tmp_path / "dataset.yaml"
    yaml_file.write_text("train: images/train\nval: images/val\n")

    with pytest.raises(ValueError):
        tuner.tune_detection(
            data_yaml=yaml_file,
            iterations=0,
        )


def test_missing_detection_yaml(tuner, tmp_path):
    with pytest.raises(FileNotFoundError):
        tuner.tune_detection(
            data_yaml=tmp_path / "missing.yaml"
        )


def test_invalid_detection_search_space():
    with pytest.raises(ValueError):
        CVHyperparameterTuner._validate_detection_space(
            {"lr0": [-0.1]}
        )


def test_invalid_classification_model_parameters_are_not_silently_accepted(
    tuner,
):
    with pytest.raises(ValueError):
        tuner._validate_search_space(
            {"optimizer": ["Adam", "SGD"]},
            {
                "learning_rate",
                "batch_size",
                "image_size",
            },
        )
