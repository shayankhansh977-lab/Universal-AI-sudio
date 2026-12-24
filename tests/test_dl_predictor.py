
import json

import numpy as np
import pandas as pd
import pytest

from PIL import Image

from dl_engine.predictor import (
    PredictionError,
    DeepLearningPredictor,
    ModelPredictor,
    predict_tabular,
    predict_images,
)


class DummyModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.last_input = None

    def predict(self, inputs, batch_size=None, verbose=0):
        self.last_input = inputs
        if callable(self.predictions):
            return self.predictions(inputs)
        return self.predictions


class DummyPreprocessor:
    def transform(self, data):
        return data.to_numpy(dtype=np.float32)


class DummyEncoder:
    classes_ = np.array(["cat", "dog"])

    def inverse_transform(self, values):
        return self.classes_[np.asarray(values, dtype=int)]


# ---------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------

def test_predictor_initialization():
    model = DummyModel([[0.8]])
    predictor = DeepLearningPredictor(model)

    assert predictor.model is model
    assert predictor.model_type == "tabular"


def test_model_predictor_alias():
    assert ModelPredictor is DeepLearningPredictor


def test_invalid_model():
    with pytest.raises(PredictionError):
        DeepLearningPredictor(None)


def test_model_without_predict():
    with pytest.raises(PredictionError):
        DeepLearningPredictor(object())


def test_invalid_task_type():
    with pytest.raises(PredictionError):
        DeepLearningPredictor(
            DummyModel([[0.5]]),
            task_type="unknown",
        )


def test_invalid_model_type():
    with pytest.raises(PredictionError):
        DeepLearningPredictor(
            DummyModel([[0.5]]),
            model_type="unknown",
        )


def test_invalid_batch_size():
    with pytest.raises(PredictionError):
        DeepLearningPredictor(
            DummyModel([[0.5]]),
            batch_size=0,
        )


def test_invalid_threshold():
    with pytest.raises(PredictionError):
        DeepLearningPredictor(
            DummyModel([[0.5]]),
            threshold=1.5,
        )


# ---------------------------------------------------------
# TABULAR PREDICTIONS
# ---------------------------------------------------------

def test_binary_classification_prediction():
    model = DummyModel(
        np.array([[0.9], [0.2], [0.7]])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="binary_classification",
    )

    result = predictor.predict_tabular(
        np.array([[1, 2], [3, 4], [5, 6]])
    )

    assert result["predictions"] == [1, 0, 1]
    assert result["number_of_samples"] == 3
    assert len(result["probabilities"]) == 3


def test_binary_class_names():
    model = DummyModel(
        np.array([[0.9], [0.1]])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="binary_classification",
        class_names=["cat", "dog"],
    )

    result = predictor.predict_tabular(
        np.array([[1], [2]])
    )

    assert result["predictions"] == ["dog", "cat"]


def test_binary_target_encoder():
    model = DummyModel(
        np.array([[0.9], [0.1]])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="binary_classification",
        target_encoder=DummyEncoder(),
    )

    result = predictor.predict_tabular(
        np.array([[1], [2]])
    )

    assert result["predictions"] == ["dog", "cat"]


def test_multiclass_prediction():
    model = DummyModel(
        np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
        ])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="multiclass_classification",
        class_names=["cat", "dog", "bird"],
    )

    result = predictor.predict_tabular(
        np.array([[1], [2]])
    )

    assert result["predictions"] == ["cat", "dog"]
    assert len(result["confidence"]) == 2


def test_regression_prediction():
    model = DummyModel(
        np.array([[100.5], [200.5]])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="regression",
    )

    result = predictor.predict_tabular(
        np.array([[1, 2], [3, 4]])
    )

    assert result["predictions"] == [100.5, 200.5]
    assert result["task_type"] == "regression"


def test_dataframe_input_with_preprocessor():
    model = DummyModel(
        np.array([[0.9], [0.2]])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="binary_classification",
        preprocessor=DummyPreprocessor(),
        feature_columns=["age", "salary"],
    )

    data = pd.DataFrame({
        "salary": [50000, 60000],
        "age": [20, 25],
    })

    result = predictor.predict_tabular(data)

    assert result["number_of_samples"] == 2
    assert model.last_input.shape == (2, 2)


def test_missing_feature_column():
    predictor = DeepLearningPredictor(
        DummyModel([[0.5]]),
        task_type="binary_classification",
        feature_columns=["age", "salary"],
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(
            pd.DataFrame({"age": [20]})
        )


def test_empty_tabular_input():
    predictor = DeepLearningPredictor(
        DummyModel([[0.5]]),
        task_type="binary_classification",
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(np.array([]))


def test_nan_tabular_input():
    predictor = DeepLearningPredictor(
        DummyModel([[0.5]]),
        task_type="binary_classification",
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(
            np.array([[1.0, np.nan]])
        )


def test_prediction_count_mismatch():
    predictor = DeepLearningPredictor(
        DummyModel([[0.5]]),
        task_type="binary_classification",
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(
            np.array([[1], [2]])
        )


def test_nan_model_predictions():
    predictor = DeepLearningPredictor(
        DummyModel(np.array([[np.nan]])),
        task_type="binary_classification",
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(
            np.array([[1]])
        )


def test_binary_probability_out_of_range():
    predictor = DeepLearningPredictor(
        DummyModel(np.array([[1.5]])),
        task_type="binary_classification",
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(
            np.array([[1]])
        )


def test_multiclass_probability_sum_validation():
    predictor = DeepLearningPredictor(
        DummyModel(np.array([[0.5, 0.2, 0.1]])),
        task_type="multiclass_classification",
    )

    with pytest.raises(PredictionError):
        predictor.predict_tabular(
            np.array([[1]])
        )


# ---------------------------------------------------------
# IMAGE PREPROCESSING AND PREDICTIONS
# ---------------------------------------------------------

def test_image_prediction_from_numpy():
    model = DummyModel(
        np.array([[0.1, 0.9]])
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="multiclass_classification",
        model_type="image",
        class_names=["cat", "dog"],
        image_size=64,
    )

    image = np.zeros((100, 150, 3), dtype=np.uint8)

    result = predictor.predict_images(image)

    assert result["predictions"] == ["dog"]
    assert result["number_of_samples"] == 1
    assert tuple(model.last_input.shape) == (1, 64, 64, 3)


def test_grayscale_image_support():
    predictor = DeepLearningPredictor(
        DummyModel([[0.8]]),
        task_type="binary_classification",
        model_type="image",
        image_size=32,
    )

    image = np.zeros((40, 50), dtype=np.uint8)

    batch = predictor._prepare_image_batch(image)

    assert tuple(batch.shape) == (1, 32, 32, 3)


def test_rgba_image_support():
    predictor = DeepLearningPredictor(
        DummyModel([[0.8]]),
        task_type="binary_classification",
        model_type="image",
        image_size=32,
    )

    image = np.zeros((40, 50, 4), dtype=np.uint8)

    batch = predictor._prepare_image_batch(image)

    assert tuple(batch.shape) == (1, 32, 32, 3)


def test_image_batch_prediction():
    model = DummyModel(
        lambda inputs: np.tile(
            np.array([[0.8, 0.2]]),
            (len(inputs), 1),
        )
    )

    predictor = DeepLearningPredictor(
        model,
        task_type="multiclass_classification",
        model_type="image",
        image_size=32,
    )

    images = [
        np.zeros((40, 50, 3), dtype=np.uint8),
        np.zeros((60, 70, 3), dtype=np.uint8),
    ]

    result = predictor.predict_images(images)

    assert result["number_of_samples"] == 2
    assert len(result["predictions"]) == 2


def test_image_path_prediction(tmp_path):
    image_path = tmp_path / "sample.png"

    Image.new(
        "RGB",
        (100, 80),
        color=(255, 0, 0),
    ).save(image_path)

    predictor = DeepLearningPredictor(
        DummyModel([[0.9]]),
        task_type="binary_classification",
        model_type="image",
        image_size=32,
    )

    result = predictor.predict_from_file(image_path)

    assert result["number_of_samples"] == 1


def test_pil_image_prediction():
    predictor = DeepLearningPredictor(
        DummyModel([[0.9]]),
        task_type="binary_classification",
        model_type="image",
        image_size=32,
    )

    image = Image.new("RGB", (50, 50))

    result = predictor.predict_images(image)

    assert result["number_of_samples"] == 1


def test_empty_image_batch():
    predictor = DeepLearningPredictor(
        DummyModel([[0.9]]),
        task_type="binary_classification",
        model_type="image",
    )

    with pytest.raises(PredictionError):
        predictor.predict_images([])


def test_invalid_image_shape():
    predictor = DeepLearningPredictor(
        DummyModel([[0.9]]),
        task_type="binary_classification",
        model_type="image",
    )

    with pytest.raises(PredictionError):
        predictor.predict_images(
            np.zeros((10, 10, 2))
        )


def test_image_prediction_nan():
    predictor = DeepLearningPredictor(
        DummyModel([[np.nan]]),
        task_type="binary_classification",
        model_type="image",
    )

    image = np.zeros((20, 20, 3), dtype=np.uint8)

    with pytest.raises(PredictionError):
        predictor.predict_images(image)


# ---------------------------------------------------------
# FILE, DATAFRAME AND JSON OUTPUT
# ---------------------------------------------------------

def test_csv_prediction(tmp_path):
    csv_path = tmp_path / "input.csv"

    pd.DataFrame({
        "feature_1": [1, 2],
        "feature_2": [3, 4],
    }).to_csv(csv_path, index=False)

    predictor = DeepLearningPredictor(
        DummyModel(np.array([[0.9], [0.2]])),
        task_type="binary_classification",
    )

    result = predictor.predict_from_file(csv_path)

    assert result["number_of_samples"] == 2


def test_predict_to_dataframe():
    predictor = DeepLearningPredictor(
        DummyModel(np.array([[0.9], [0.2]])),
        task_type="binary_classification",
    )

    dataframe = predictor.predict_to_dataframe(
        np.array([[1], [2]])
    )

    assert isinstance(dataframe, pd.DataFrame)
    assert "prediction" in dataframe.columns
    assert "confidence" in dataframe.columns


def test_json_output():
    predictor = DeepLearningPredictor(
        DummyModel(np.array([[0.9]])),
        task_type="binary_classification",
    )

    result = predictor.predict_tabular(
        np.array([[1]])
    )

    json_output = predictor.to_json(result)
    parsed = json.loads(json_output)

    assert parsed["status"] if "status" in parsed else True
    assert parsed["predictions"] == [1]


def test_invalid_json_input():
    with pytest.raises(PredictionError):
        DeepLearningPredictor.to_json("invalid")


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def test_predict_tabular_helper():
    result = predict_tabular(
        DummyModel([[0.9]]),
        np.array([[1]]),
        task_type="binary_classification",
    )

    assert result["predictions"] == [1]


def test_predict_images_helper():
    result = predict_images(
        DummyModel([[0.9]]),
        np.zeros((20, 20, 3), dtype=np.uint8),
        task_type="binary_classification",
        image_size=32,
    )

    assert result["predictions"] == [1]
