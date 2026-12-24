
"""
Universal AI Studio - Deep Learning Pipeline Manager Tests

Tests pipeline validation, initialization, dataset handling, preprocessing,
model selection/building, training, evaluation, prediction, export,
complete workflows, status and reset.

Heavy TensorFlow training is mocked to keep tests CPU/RAM friendly.
"""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_engine.pipeline_manager as pm

DeepLearningPipeline = pm.DeepLearningPipeline
PipelineError = pm.PipelineError


# =========================================================
# MOCK COMPONENTS
# =========================================================

class FakeLoader:
    def __init__(self, workspace_dir=None):
        self.workspace_dir = workspace_dir

    def load_dataset(self, path, dataset_type="auto"):
        if dataset_type == "tabular":
            return {
                "dataset_type": "tabular",
                "dataframe": pd.DataFrame({
                    "age": [20, 25, 30, 35, 40, 45],
                    "salary": [20000, 30000, 40000, 50000, 60000, 70000],
                    "target": [0, 0, 0, 1, 1, 1],
                }),
                "analysis": {"rows": 6, "columns": 3},
            }

        return {
            "dataset_type": "image",
            "total_images": 6,
            "valid_images": 6,
            "invalid_images": 0,
            "class_names": ["cats", "dogs"],
            "num_classes": 2,
            "class_counts": {"cats": 3, "dogs": 3},
            "images": [
                {"path": "cat1.jpg", "label": "cats"},
                {"path": "cat2.jpg", "label": "cats"},
                {"path": "cat3.jpg", "label": "cats"},
                {"path": "dog1.jpg", "label": "dogs"},
                {"path": "dog2.jpg", "label": "dogs"},
                {"path": "dog3.jpg", "label": "dogs"},
            ],
        }


class FakePreprocessor:
    def __init__(self, random_state=42):
        self.random_state = random_state

    def prepare_tabular(self, **kwargs):
        return {
            "X_train": np.zeros((4, 2), dtype=np.float32),
            "X_validation": np.zeros((1, 2), dtype=np.float32),
            "X_test": np.zeros((1, 2), dtype=np.float32),
            "y_train": np.array([0, 0, 1, 1]),
            "y_validation": np.array([0]),
            "y_test": np.array([1]),
            "preprocessor": object(),
            "target_encoder": object(),
            "feature_columns": ["age", "salary"],
            "classes": np.array([0, 1]),
            "task_type": "classification",
            "report": {"cleaned_rows": 6},
        }

    def prepare_image_datasets(self, **kwargs):
        return {
            "train_dataset": "train_dataset",
            "validation_dataset": "validation_dataset",
            "test_dataset": "test_dataset",
            "image_size": kwargs["image_size"],
            "class_names": ["cats", "dogs"],
            "report": {"total_images": 6},
        }


class FakeTrainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def train(self, **kwargs):
        return SimpleNamespace(
            history={"loss": [0.5, 0.3]},
            to_dict=lambda: {
                "epochs_completed": 2,
                "final_loss": 0.3,
            },
        )


class FakeEvaluator:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def evaluate(self, **kwargs):
        return {
            "accuracy": 0.95,
            "loss": 0.12,
            "task_type": kwargs.get("task_type"),
        }

    def generate_report(self, result):
        return {"summary": "Evaluation successful", **result}


class FakePredictor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def predict(self, data, batch_size=None):
        return {
            "predictions": [1],
            "batch_size": batch_size,
        }

    def predict_from_file(self, file_path, batch_size=None):
        return {
            "predictions": [1],
            "file_path": str(file_path),
        }


class FakeExporter:
    def __init__(self, output_dir=None):
        self.output_dir = output_dir

    def export(self, **kwargs):
        return {
            "success": True,
            "output_dir": self.output_dir,
            "model_name": kwargs.get("model_name"),
        }


class FakeModelBuilder:
    @staticmethod
    def build_model(**kwargs):
        return SimpleNamespace(
            model_type="fake_model",
            config=kwargs,
        )


# =========================================================
# FIXTURES
# =========================================================

@pytest.fixture
def pipeline_factory(monkeypatch, tmp_path):

    monkeypatch.setattr(pm, "DatasetLoader", FakeLoader)
    monkeypatch.setattr(pm, "DataPreprocessor", FakePreprocessor)
    monkeypatch.setattr(pm, "DeepLearningTrainer", FakeTrainer)
    monkeypatch.setattr(pm, "ModelEvaluator", FakeEvaluator)
    monkeypatch.setattr(pm, "DeepLearningPredictor", FakePredictor)
    monkeypatch.setattr(pm, "ModelExporter", FakeExporter)

    monkeypatch.setattr(pm, "ANNModelBuilder", FakeModelBuilder)
    monkeypatch.setattr(pm, "CNNModelBuilder", FakeModelBuilder)
    monkeypatch.setattr(pm, "TransferLearningBuilder", FakeModelBuilder)

    def factory(**kwargs):
        return DeepLearningPipeline(
            workspace_dir=tmp_path / "workspace",
            export_dir=tmp_path / "exports",
            **kwargs,
        )

    return factory


@pytest.fixture
def pipeline(pipeline_factory):
    return pipeline_factory()


def prepare_fake_tabular(pipeline):
    pipeline.dataset = {
        "dataset_type": "tabular",
        "dataframe": pd.DataFrame({
            "age": [20, 25, 30, 35],
            "salary": [20000, 30000, 40000, 50000],
            "target": [0, 0, 1, 1],
        }),
        "analysis": {"rows": 4},
    }
    pipeline.dataset_type = "tabular"
    pipeline.prepared_data = {
        "X_train": np.zeros((4, 2)),
        "X_validation": np.zeros((1, 2)),
        "X_test": np.zeros((1, 2)),
        "y_train": np.array([0, 0, 1, 1]),
        "y_validation": np.array([0]),
        "y_test": np.array([1]),
        "preprocessor": object(),
        "target_encoder": object(),
        "feature_columns": ["age", "salary"],
        "classes": np.array([0, 1]),
        "report": {},
    }
    pipeline.task_type = "binary_classification"
    pipeline.model_type = "tabular"
    pipeline.target_column = "target"
    pipeline.feature_columns = ["age", "salary"]
    pipeline.class_names = np.array([0, 1])


def prepare_fake_image(pipeline):
    pipeline.dataset = {
        "dataset_type": "image",
        "total_images": 6,
        "class_names": ["cats", "dogs"],
        "images": [],
    }
    pipeline.dataset_type = "image"
    pipeline.prepared_data = {
        "train_dataset": "train",
        "validation_dataset": "validation",
        "test_dataset": "test",
        "image_size": (128, 128),
        "class_names": ["cats", "dogs"],
    }
    pipeline.task_type = "binary_classification"
    pipeline.model_type = "image"
    pipeline.image_size = (128, 128)
    pipeline.class_names = ["cats", "dogs"]


# =========================================================
# INITIALIZATION TESTS
# =========================================================

def test_pipeline_initialization(pipeline):
    assert isinstance(pipeline, DeepLearningPipeline)


def test_default_workspace_directory(pipeline, tmp_path):
    assert pipeline.workspace_dir == tmp_path / "workspace"


def test_default_export_directory(pipeline, tmp_path):
    assert pipeline.export_dir == tmp_path / "exports"


def test_workspace_directory_created(pipeline):
    assert pipeline.workspace_dir.exists()


def test_export_directory_created(pipeline):
    assert pipeline.export_dir.exists()


def test_default_random_state(pipeline):
    assert pipeline.random_state == 42


def test_default_epochs(pipeline):
    assert pipeline.default_epochs == 20


def test_default_batch_size(pipeline):
    assert pipeline.default_batch_size == 16


def test_default_patience(pipeline):
    assert pipeline.early_stopping_patience == 5


def test_default_threshold(pipeline):
    assert pipeline.threshold == 0.5


def test_default_verbose(pipeline):
    assert pipeline.verbose == 1


@pytest.mark.parametrize(
    "argument,value",
    [
        ("random_state", 0),
        ("random_state", -1),
        ("default_epochs", 0),
        ("default_epochs", -5),
        ("default_batch_size", 0),
        ("default_batch_size", -1),
        ("early_stopping_patience", 0),
        ("early_stopping_patience", -2),
        ("default_epochs", True),
        ("default_batch_size", 2.5),
    ],
)
def test_invalid_positive_integer_configuration(
    pipeline_factory,
    argument,
    value,
):
    with pytest.raises(PipelineError):
        pipeline_factory(**{argument: value})


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_threshold_configuration(
    pipeline_factory,
    threshold,
):
    with pytest.raises(PipelineError):
        pipeline_factory(threshold=threshold)


@pytest.mark.parametrize("verbose", [-1, 3, 5, True, "1"])
def test_invalid_verbose_configuration(
    pipeline_factory,
    verbose,
):
    with pytest.raises(PipelineError):
        pipeline_factory(verbose=verbose)


# =========================================================
# VALIDATION HELPER TESTS
# =========================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (1, 1),
        (10, 10),
        (np.int64(5), 5),
    ],
)
def test_positive_integer_valid(value, expected):
    assert DeepLearningPipeline._positive_integer(
        value,
        "value",
    ) == expected


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5, "5", None],
)
def test_positive_integer_invalid(value):
    with pytest.raises(PipelineError):
        DeepLearningPipeline._positive_integer(value, "value")


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, 0.0),
        (0.5, 0.5),
        (1, 1.0),
        (np.float32(0.7), pytest.approx(0.7)),
    ],
)
def test_threshold_valid(value, expected):
    assert DeepLearningPipeline._validate_threshold(value) == expected


@pytest.mark.parametrize(
    "value",
    [-1, 1.1, float("nan"), float("inf"), "0.5", None, True],
)
def test_threshold_invalid(value):
    with pytest.raises(PipelineError):
        DeepLearningPipeline._validate_threshold(value)


@pytest.mark.parametrize(
    "task,classes,expected",
    [
        ("regression", None, "regression"),
        ("classification", None, "binary_classification"),
        ("binary", None, "binary_classification"),
        ("binary_classification", 2, "binary_classification"),
        ("classification", 3, "multiclass_classification"),
        ("multiclass", 3, "multiclass_classification"),
        ("multi_class", 3, "multiclass_classification"),
        ("multiclass_classification", 4, "multiclass_classification"),
    ],
)
def test_normalize_task_valid(task, classes, expected):
    assert DeepLearningPipeline._normalize_task(
        task,
        classes,
    ) == expected


def test_normalize_task_rejects_invalid():
    with pytest.raises(PipelineError):
        DeepLearningPipeline._normalize_task("unknown")


@pytest.mark.parametrize(
    "value,expected",
    [
        ("auto", "auto"),
        ("automatic", "auto"),
        ("ann", "ann"),
        ("tabular", "ann"),
        ("cnn", "cnn"),
        ("image", "cnn"),
        ("transfer", "transfer_learning"),
        ("transfer_learning", "transfer_learning"),
        ("Transfer Learning", "transfer_learning"),
    ],
)
def test_normalize_model_type_valid(value, expected):
    assert DeepLearningPipeline._normalize_model_type(value) == expected


def test_normalize_model_type_rejects_invalid():
    with pytest.raises(PipelineError):
        DeepLearningPipeline._normalize_model_type("random_forest")


# =========================================================
# DATASET LOADING TESTS
# =========================================================

def test_load_tabular_dataset(pipeline):
    result = pipeline.load_dataset("sample.csv", "tabular")

    assert result["dataset_type"] == "tabular"
    assert pipeline.dataset_type == "tabular"
    assert pipeline.dataset is not None


def test_load_image_dataset(pipeline):
    result = pipeline.load_dataset("images.zip", "image")

    assert result["dataset_type"] == "image"
    assert pipeline.dataset_type == "image"


def test_load_dataset_resets_previous_model(pipeline):
    pipeline.model = object()
    pipeline.training_result = object()

    pipeline.load_dataset("sample.csv", "tabular")

    assert pipeline.model is None
    assert pipeline.training_result is None


def test_load_dataset_resets_prepared_data(pipeline):
    pipeline.prepared_data = {"old": True}

    pipeline.load_dataset("sample.csv", "tabular")

    assert pipeline.prepared_data is None


def test_load_dataset_resets_evaluation(pipeline):
    pipeline.evaluation_result = {"old": True}
    pipeline.load_dataset("sample.csv", "tabular")

    assert pipeline.evaluation_result is None


def test_load_dataset_resets_predictor(pipeline):
    pipeline.predictor = object()
    pipeline.load_dataset("sample.csv", "tabular")

    assert pipeline.predictor is None


def test_load_dataset_resets_export(pipeline):
    pipeline.export_result = {"old": True}
    pipeline.load_dataset("sample.csv", "tabular")

    assert pipeline.export_result is None


def test_load_dataset_requires_existing_loader_result(pipeline):
    pipeline.dataset = None

    with pytest.raises(PipelineError):
        pipeline.analyze_dataset()


def test_analyze_tabular_dataset(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")

    result = pipeline.analyze_dataset()

    assert result["rows"] == 6


def test_analyze_image_dataset(pipeline):
    pipeline.load_dataset("images.zip", "image")

    result = pipeline.analyze_dataset()

    assert result["dataset_type"] == "image"
    assert result["total_images"] == 6
    assert result["num_classes"] == 2


def test_analyze_without_dataset(pipeline):
    with pytest.raises(PipelineError):
        pipeline.analyze_dataset()


# =========================================================
# TABULAR PREPROCESSING TESTS
# =========================================================

def test_prepare_tabular_data(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")

    result = pipeline.prepare_tabular_data(
        target_column="target",
    )

    assert "X_train" in result
    assert pipeline.task_type == "binary_classification"
    assert pipeline.target_column == "target"


def test_prepare_tabular_requires_dataset(pipeline):
    with pytest.raises(PipelineError):
        pipeline.prepare_tabular_data("target")


def test_prepare_tabular_rejects_image_dataset(pipeline):
    pipeline.load_dataset("images.zip", "image")

    with pytest.raises(PipelineError):
        pipeline.prepare_tabular_data("target")


@pytest.mark.parametrize(
    "target",
    ["", " ", None, 123],
)
def test_prepare_tabular_rejects_invalid_target(pipeline, target):
    pipeline.load_dataset("sample.csv", "tabular")

    with pytest.raises(PipelineError):
        pipeline.prepare_tabular_data(target)


def test_prepare_tabular_stores_feature_columns(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")
    pipeline.prepare_tabular_data("target")

    assert pipeline.feature_columns == ["age", "salary"]


def test_prepare_tabular_sets_model_type(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")
    pipeline.prepare_tabular_data("target")

    assert pipeline.model_type == "tabular"


def test_prepare_tabular_clears_old_model(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")
    pipeline.model = object()

    pipeline.prepare_tabular_data("target")

    assert pipeline.model is None


def test_prepare_tabular_clears_old_training(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")
    pipeline.training_result = object()

    pipeline.prepare_tabular_data("target")

    assert pipeline.training_result is None


# =========================================================
# IMAGE PREPROCESSING TESTS
# =========================================================

def test_prepare_image_data(pipeline):
    pipeline.load_dataset("images.zip", "image")

    result = pipeline.prepare_image_data()

    assert result["image_size"] == (128, 128)
    assert pipeline.model_type == "image"


def test_prepare_image_requires_dataset(pipeline):
    with pytest.raises(PipelineError):
        pipeline.prepare_image_data()


def test_prepare_image_rejects_tabular_dataset(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")

    with pytest.raises(PipelineError):
        pipeline.prepare_image_data()


@pytest.mark.parametrize(
    "image_size",
    [128, (128,), (128, 128, 3), "128x128", None],
)
def test_prepare_image_rejects_invalid_image_size(
    pipeline,
    image_size,
):
    pipeline.load_dataset("images.zip", "image")

    with pytest.raises(PipelineError):
        pipeline.prepare_image_data(image_size=image_size)


def test_prepare_image_stores_class_names(pipeline):
    pipeline.load_dataset("images.zip", "image")
    pipeline.prepare_image_data()

    assert pipeline.class_names == ["cats", "dogs"]


def test_prepare_image_stores_image_size(pipeline):
    pipeline.load_dataset("images.zip", "image")
    pipeline.prepare_image_data(image_size=(96, 128))

    assert pipeline.image_size == (96, 128)


def test_prepare_image_rejects_invalid_batch_size(pipeline):
    pipeline.load_dataset("images.zip", "image")

    with pytest.raises(PipelineError):
        pipeline.prepare_image_data(batch_size=0)


# =========================================================
# MODEL RECOMMENDATION TESTS
# =========================================================

def test_recommend_model_requires_prepared_data(pipeline):
    with pytest.raises(PipelineError):
        pipeline.recommend_model()


def test_recommend_tabular_ann(pipeline):
    prepare_fake_tabular(pipeline)

    result = pipeline.recommend_model("auto")

    assert result["model_type"] == "ann"


def test_recommend_explicit_ann(pipeline):
    prepare_fake_tabular(pipeline)

    result = pipeline.recommend_model("ann")

    assert result["model_type"] == "ann"


def test_recommend_tabular_rejects_cnn(pipeline):
    prepare_fake_tabular(pipeline)

    with pytest.raises(PipelineError):
        pipeline.recommend_model("cnn")


def test_recommend_image_auto_selects_cnn(pipeline):
    prepare_fake_image(pipeline)

    result = pipeline.recommend_model("auto")

    assert result["model_type"] == "cnn"


def test_recommend_image_transfer_learning(pipeline):
    prepare_fake_image(pipeline)

    result = pipeline.recommend_model("transfer_learning")

    assert result["model_type"] == "transfer_learning"


def test_recommend_image_rejects_ann(pipeline):
    prepare_fake_image(pipeline)

    with pytest.raises(PipelineError):
        pipeline.recommend_model("ann")


# =========================================================
# MODEL BUILDING TESTS
# =========================================================

def test_build_ann_model(pipeline):
    prepare_fake_tabular(pipeline)

    model = pipeline.build_model("ann")

    assert model is not None
    assert pipeline.model_type == "tabular"


def test_build_cnn_model(pipeline):
    prepare_fake_image(pipeline)

    model = pipeline.build_model("cnn")

    assert model is not None
    assert pipeline.model_type == "image"


def test_build_transfer_learning_model(pipeline):
    prepare_fake_image(pipeline)

    model = pipeline.build_model(
        model_type="transfer_learning",
        architecture="mobilenetv2",
    )

    assert model is not None


def test_build_model_requires_prepared_data(pipeline):
    with pytest.raises(PipelineError):
        pipeline.build_model()


def test_build_model_rejects_non_dictionary_config(pipeline):
    prepare_fake_tabular(pipeline)

    with pytest.raises(PipelineError):
        pipeline.build_model(config="invalid")


@pytest.mark.parametrize(
    "architecture",
    ["mobilenetv2", "efficientnetb0", "resnet50"],
)
def test_supported_transfer_architectures(pipeline, architecture):
    prepare_fake_image(pipeline)

    model = pipeline.build_model(
        model_type="transfer_learning",
        architecture=architecture,
    )

    assert model is not None


def test_unsupported_transfer_architecture(pipeline):
    prepare_fake_image(pipeline)

    with pytest.raises(PipelineError):
        pipeline.build_model(
            model_type="transfer_learning",
            architecture="unknown_model",
        )


def test_build_model_stores_training_configuration(pipeline):
    prepare_fake_tabular(pipeline)

    pipeline.build_model(
        model_type="ann",
        config={"dropout": 0.2},
    )

    assert pipeline.training_config["selected_model"] == "ann"
    assert pipeline.training_config["model_config"]["dropout"] == 0.2


# =========================================================
# TRAINING TESTS
# =========================================================

def test_train_requires_model(pipeline):
    prepare_fake_tabular(pipeline)

    with pytest.raises(PipelineError):
        pipeline.train()


def test_train_requires_prepared_data(pipeline):
    pipeline.model = object()
    pipeline.prepared_data = None

    with pytest.raises(PipelineError):
        pipeline.train()


def test_train_tabular_model(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    result = pipeline.train(epochs=2)

    assert result is not None
    assert pipeline.training_result is not None


def test_train_image_model(pipeline):
    prepare_fake_image(pipeline)
    pipeline.model = object()

    result = pipeline.train(epochs=2)

    assert result is not None


@pytest.mark.parametrize(
    "argument,value",
    [
        ("epochs", 0),
        ("epochs", -1),
        ("batch_size", 0),
        ("batch_size", -1),
        ("epochs", True),
    ],
)
def test_train_rejects_invalid_training_parameters(
    pipeline,
    argument,
    value,
):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    with pytest.raises(PipelineError):
        pipeline.train(**{argument: value})


def test_train_saves_training_configuration(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    pipeline.train(epochs=3, batch_size=4)

    assert pipeline.training_config["epochs_requested"] == 3
    assert pipeline.training_config["batch_size"] == 4


def test_train_clears_old_evaluation(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()
    pipeline.evaluation_result = {"old": True}

    pipeline.train()

    assert pipeline.evaluation_result is None


def test_train_clears_old_predictor(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()
    pipeline.predictor = object()

    pipeline.train()

    assert pipeline.predictor is None


# =========================================================
# IMAGE LABEL EXTRACTION TESTS
# =========================================================

class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def numpy(self):
        return self.value


def test_extract_image_test_labels():
    dataset = [
        (None, FakeTensor([0, 1])),
        (None, FakeTensor([1, 0])),
    ]

    labels = DeepLearningPipeline._get_image_test_labels(dataset)

    np.testing.assert_array_equal(labels, [0, 1, 1, 0])


def test_extract_image_test_labels_empty():
    with pytest.raises(PipelineError):
        DeepLearningPipeline._get_image_test_labels([])


# =========================================================
# EVALUATION TESTS
# =========================================================

def test_evaluate_requires_model(pipeline):
    with pytest.raises(PipelineError):
        pipeline.evaluate()


def test_evaluate_requires_training(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    with pytest.raises(PipelineError):
        pipeline.evaluate()


def test_evaluate_tabular_model(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()
    pipeline.training_result = object()

    result = pipeline.evaluate()

    assert result["accuracy"] == 0.95
    assert pipeline.evaluation_report is not None


def test_evaluate_image_model(pipeline):
    prepare_fake_image(pipeline)
    pipeline.model = object()
    pipeline.training_result = object()

    pipeline._get_image_test_labels = lambda dataset: np.array([0, 1])

    result = pipeline.evaluate()

    assert result["accuracy"] == 0.95


# =========================================================
# PREDICTOR TESTS
# =========================================================

def test_create_predictor_requires_model(pipeline):
    with pytest.raises(PipelineError):
        pipeline.create_predictor()


def test_create_tabular_predictor(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    predictor = pipeline.create_predictor()

    assert isinstance(predictor, FakePredictor)


def test_create_image_predictor(pipeline):
    prepare_fake_image(pipeline)
    pipeline.model = object()

    predictor = pipeline.create_predictor()

    assert isinstance(predictor, FakePredictor)


def test_predict_tabular_data(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    result = pipeline.predict(
        pd.DataFrame({"age": [25], "salary": [30000]})
    )

    assert result["predictions"] == [1]


def test_predict_from_file(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    result = pipeline.predict_from_file("new_data.csv")

    assert result["predictions"] == [1]


# =========================================================
# EXPORT TESTS
# =========================================================

def test_export_requires_model(pipeline):
    with pytest.raises(PipelineError):
        pipeline.export_model()


def test_export_requires_training(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()

    with pytest.raises(PipelineError):
        pipeline.export_model()


def test_export_requires_evaluation(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()
    pipeline.training_result = object()

    with pytest.raises(PipelineError):
        pipeline.export_model()


def test_export_tabular_model(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.model = object()
    pipeline.training_result = object()
    pipeline.evaluation_result = {"accuracy": 0.95}
    pipeline.evaluation_report = {"accuracy": 0.95}

    result = pipeline.export_model()

    assert result["success"] is True
    assert pipeline.export_result is not None


def test_export_image_model(pipeline):
    prepare_fake_image(pipeline)
    pipeline.model = object()
    pipeline.training_result = object()
    pipeline.evaluation_result = {"accuracy": 0.95}
    pipeline.evaluation_report = {"accuracy": 0.95}

    result = pipeline.export_model()

    assert result["success"] is True


# =========================================================
# STATUS AND RESET TESTS
# =========================================================

def test_initial_pipeline_status(pipeline):
    status = pipeline.get_status()

    assert status["dataset_loaded"] is False
    assert status["model_built"] is False
    assert status["model_trained"] is False
    assert status["model_evaluated"] is False


def test_status_after_dataset_load(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")

    status = pipeline.get_status()

    assert status["dataset_loaded"] is True
    assert status["dataset_type"] == "tabular"


def test_status_after_model_build(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.build_model("ann")

    assert pipeline.get_status()["model_built"] is True


def test_status_after_training(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.build_model("ann")
    pipeline.train()

    assert pipeline.get_status()["model_trained"] is True


def test_status_after_evaluation(pipeline):
    prepare_fake_tabular(pipeline)
    pipeline.build_model("ann")
    pipeline.train()
    pipeline.evaluate()

    assert pipeline.get_status()["model_evaluated"] is True


def test_reset_returns_true(pipeline):
    assert pipeline.reset() is True


def test_reset_clears_dataset(pipeline):
    pipeline.load_dataset("sample.csv", "tabular")
    pipeline.reset()

    assert pipeline.dataset is None


def test_reset_clears_model(pipeline):
    pipeline.model = object()
    pipeline.reset()

    assert pipeline.model is None


def test_reset_clears_training_result(pipeline):
    pipeline.training_result = object()
    pipeline.reset()

    assert pipeline.training_result is None


def test_reset_clears_evaluation(pipeline):
    pipeline.evaluation_result = object()
    pipeline.reset()

    assert pipeline.evaluation_result is None


def test_reset_clears_predictor(pipeline):
    pipeline.predictor = object()
    pipeline.reset()

    assert pipeline.predictor is None


def test_reset_clears_export(pipeline):
    pipeline.export_result = object()
    pipeline.reset()

    assert pipeline.export_result is None


def test_reset_clears_pipeline_timestamps(pipeline):
    pipeline.pipeline_started_at = 123
    pipeline.pipeline_completed_at = 456

    pipeline.reset()

    assert pipeline.pipeline_started_at is None
    assert pipeline.pipeline_completed_at is None


# =========================================================
# ALIAS AND CONVENIENCE FUNCTION TESTS
# =========================================================

def test_pipeline_manager_alias():
    assert pm.PipelineManager is DeepLearningPipeline


def test_deep_learning_pipeline_manager_alias():
    assert pm.DeepLearningPipelineManager is DeepLearningPipeline


def test_tabular_convenience_function_exists():
    assert callable(pm.run_tabular_pipeline)


def test_image_convenience_function_exists():
    assert callable(pm.run_image_pipeline)


# =========================================================
# COMPLETE WORKFLOW TESTS
# =========================================================

def test_run_tabular_pipeline_workflow(pipeline, monkeypatch):
    fake_training = SimpleNamespace(
        to_dict=lambda: {"epochs_completed": 2}
    )

    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda *args, **kwargs: {"dataset_type": "tabular"},
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_tabular_data",
        lambda **kwargs: {"prepared": True},
    )
    monkeypatch.setattr(
        pipeline,
        "build_model",
        lambda **kwargs: "fake_ann",
    )
    monkeypatch.setattr(
        pipeline,
        "train",
        lambda **kwargs: fake_training,
    )
    monkeypatch.setattr(
        pipeline,
        "evaluate",
        lambda: {"accuracy": 0.95},
    )
    monkeypatch.setattr(
        pipeline,
        "create_predictor",
        lambda: "fake_predictor",
    )
    monkeypatch.setattr(
        pipeline,
        "export_model",
        lambda: {"success": True},
    )

    result = pipeline.run_tabular_pipeline(
        dataset_path="sample.csv",
        target_column="target",
        export=True,
    )

    assert result["success"] is True
    assert result["evaluation"]["accuracy"] == 0.95
    assert result["export"]["success"] is True
    assert "execution_time_seconds" in result


def test_run_tabular_pipeline_without_export(pipeline, monkeypatch):
    fake_training = SimpleNamespace(
        to_dict=lambda: {"epochs_completed": 2}
    )

    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_tabular_data",
        lambda **kwargs: {},
    )
    monkeypatch.setattr(
        pipeline,
        "build_model",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        pipeline,
        "train",
        lambda **kwargs: fake_training,
    )
    monkeypatch.setattr(
        pipeline,
        "evaluate",
        lambda: {"accuracy": 0.9},
    )
    monkeypatch.setattr(
        pipeline,
        "create_predictor",
        lambda: object(),
    )

    result = pipeline.run_tabular_pipeline(
        dataset_path="sample.csv",
        target_column="target",
        export=False,
    )

    assert result["success"] is True
    assert result["export"] is None


def test_run_tabular_pipeline_wraps_errors(pipeline, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("test error")
        ),
    )

    with pytest.raises(PipelineError):
        pipeline.run_tabular_pipeline(
            "sample.csv",
            "target",
        )


def test_run_image_pipeline_cnn(pipeline, monkeypatch):
    fake_training = SimpleNamespace(
        to_dict=lambda: {"epochs_completed": 2}
    )

    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda *args, **kwargs: {"dataset_type": "image"},
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_image_data",
        lambda **kwargs: {"prepared": True},
    )
    monkeypatch.setattr(
        pipeline,
        "build_model",
        lambda **kwargs: "fake_cnn",
    )
    monkeypatch.setattr(
        pipeline,
        "train",
        lambda **kwargs: fake_training,
    )
    monkeypatch.setattr(
        pipeline,
        "evaluate",
        lambda: {"accuracy": 0.95},
    )
    monkeypatch.setattr(
        pipeline,
        "create_predictor",
        lambda: "fake_predictor",
    )
    monkeypatch.setattr(
        pipeline,
        "export_model",
        lambda: {"success": True},
    )

    result = pipeline.run_image_pipeline(
        dataset_path="images.zip",
        model_type="cnn",
    )

    assert result["success"] is True
    assert result["evaluation"]["accuracy"] == 0.95


def test_run_image_pipeline_transfer_learning(pipeline, monkeypatch):
    fake_training = SimpleNamespace(
        to_dict=lambda: {"epochs_completed": 2}
    )

    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_image_data",
        lambda **kwargs: {},
    )

    captured = {}

    def fake_build_model(**kwargs):
        captured.update(kwargs)
        return "fake_transfer_model"

    monkeypatch.setattr(pipeline, "build_model", fake_build_model)
    monkeypatch.setattr(pipeline, "train", lambda **kwargs: fake_training)
    monkeypatch.setattr(pipeline, "evaluate", lambda: {"accuracy": 0.9})
    monkeypatch.setattr(pipeline, "create_predictor", lambda: object())
    monkeypatch.setattr(pipeline, "export_model", lambda: {"success": True})

    result = pipeline.run_image_pipeline(
        dataset_path="images.zip",
        model_type="transfer_learning",
        architecture="mobilenetv2",
        transfer_config={
            "freeze_base": True,
            "fine_tune": False,
        },
    )

    assert result["success"] is True
    assert captured["model_type"] == "transfer_learning"
    assert captured["architecture"] == "mobilenetv2"


def test_run_image_pipeline_auto_selects_cnn(pipeline, monkeypatch):
    fake_training = SimpleNamespace(
        to_dict=lambda: {"epochs_completed": 2}
    )

    monkeypatch.setattr(pipeline, "load_dataset", lambda *a, **k: {})
    monkeypatch.setattr(pipeline, "prepare_image_data", lambda **k: {})

    captured = {}

    def fake_build_model(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "build_model", fake_build_model)
    monkeypatch.setattr(pipeline, "train", lambda **k: fake_training)
    monkeypatch.setattr(pipeline, "evaluate", lambda: {})
    monkeypatch.setattr(pipeline, "create_predictor", lambda: object())

    result = pipeline.run_image_pipeline(
        dataset_path="images.zip",
        model_type="auto",
        export=False,
    )

    assert result["success"] is True
    assert captured["model_type"] == "cnn"


def test_run_image_pipeline_wraps_errors(pipeline, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("image error")
        ),
    )

    with pytest.raises(PipelineError):
        pipeline.run_image_pipeline("images.zip")


# =========================================================
# FINAL API TESTS
# =========================================================

def test_supported_model_types():
    assert "ann" in DeepLearningPipeline.SUPPORTED_MODEL_TYPES
    assert "cnn" in DeepLearningPipeline.SUPPORTED_MODEL_TYPES
    assert "transfer_learning" in DeepLearningPipeline.SUPPORTED_MODEL_TYPES


def test_supported_transfer_architectures():
    assert "mobilenetv2" in DeepLearningPipeline.SUPPORTED_TRANSFER_ARCHITECTURES
    assert "efficientnetb0" in DeepLearningPipeline.SUPPORTED_TRANSFER_ARCHITECTURES
    assert "resnet50" in DeepLearningPipeline.SUPPORTED_TRANSFER_ARCHITECTURES


def test_pipeline_error_is_exception():
    assert issubclass(PipelineError, Exception)


def test_pipeline_initial_timestamps_are_none(pipeline):
    assert pipeline.pipeline_started_at is None
    assert pipeline.pipeline_completed_at is None


def test_pipeline_initial_training_config_is_empty(pipeline):
    assert pipeline.training_config == {}


def test_pipeline_initial_task_type_is_none(pipeline):
    assert pipeline.task_type is None


def test_pipeline_initial_model_type_is_none(pipeline):
    assert pipeline.model_type is None
