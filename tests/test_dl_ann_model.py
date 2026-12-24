import numpy as np
import pytest
import tensorflow as tf

from dl_engine.ann_model import (
    ANNModelBuilder,
    ANNModelError,
    build_ann_model,
)


def test_build_binary_classification_model():
    model = build_ann_model(
        input_dim=5,
        task_type="binary_classification",
        num_classes=2,
    )

    assert model.input_shape == (None, 5)
    assert model.output_shape == (None, 1)
    assert model.loss == "binary_crossentropy"


def test_build_multiclass_classification_model():
    model = build_ann_model(
        input_dim=8,
        task_type="multiclass_classification",
        num_classes=4,
    )

    assert model.input_shape == (None, 8)
    assert model.output_shape == (None, 4)
    assert model.loss == "sparse_categorical_crossentropy"


def test_build_regression_model():
    model = build_ann_model(
        input_dim=6,
        task_type="regression",
    )

    assert model.input_shape == (None, 6)
    assert model.output_shape == (None, 1)
    assert model.loss == "mse"


def test_binary_model_can_train():
    model = build_ann_model(
        input_dim=4,
        task_type="binary_classification",
        num_classes=2,
        config={"hidden_layers": [16, 8], "dropout": 0.1},
    )

    x = np.random.random((20, 4)).astype("float32")
    y = np.random.randint(0, 2, size=(20, 1)).astype("float32")

    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)

    assert "loss" in history.history
    assert len(history.history["loss"]) == 1


def test_multiclass_model_can_train():
    model = build_ann_model(
        input_dim=4,
        task_type="multiclass_classification",
        num_classes=3,
    )

    x = np.random.random((18, 4)).astype("float32")
    y = np.random.randint(0, 3, size=(18,)).astype("int32")

    history = model.fit(x, y, epochs=1, batch_size=3, verbose=0)

    assert "loss" in history.history


def test_regression_model_can_train():
    model = build_ann_model(
        input_dim=3,
        task_type="regression",
    )

    x = np.random.random((20, 3)).astype("float32")
    y = np.random.random((20, 1)).astype("float32")

    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)

    assert "loss" in history.history


def test_automatic_architecture_selection():
    layers = ANNModelBuilder.get_default_architecture(
        input_dim=10,
        sample_count=1000,
    )

    assert isinstance(layers, list)
    assert len(layers) >= 1
    assert all(isinstance(value, int) and value > 0 for value in layers)


def test_custom_architecture():
    model = build_ann_model(
        input_dim=5,
        task_type="regression",
        config={
            "hidden_layers": [64, 32, 16],
            "activation": "relu",
            "dropout": 0.25,
            "optimizer": "adam",
            "learning_rate": 0.001,
        },
    )

    assert model.ann_config["hidden_layers"] == [64, 32, 16]
    assert model.ann_config["dropout"] == 0.25


def test_batch_normalization_option():
    model = build_ann_model(
        input_dim=5,
        task_type="regression",
        config={
            "hidden_layers": [16, 8],
            "batch_normalization": True,
        },
    )

    layer_names = [layer.name for layer in model.layers]

    assert "batch_norm_1" in layer_names
    assert "batch_norm_2" in layer_names


def test_invalid_input_dimension():
    with pytest.raises(ANNModelError):
        build_ann_model(
            input_dim=0,
            task_type="regression",
        )


def test_invalid_binary_class_count():
    with pytest.raises(ANNModelError):
        build_ann_model(
            input_dim=5,
            task_type="binary_classification",
            num_classes=3,
        )


def test_invalid_multiclass_count():
    with pytest.raises(ANNModelError):
        build_ann_model(
            input_dim=5,
            task_type="multiclass_classification",
            num_classes=2,
        )


def test_invalid_dropout():
    with pytest.raises(ANNModelError):
        build_ann_model(
            input_dim=5,
            task_type="regression",
            config={"dropout": 1.0},
        )


def test_invalid_optimizer():
    with pytest.raises(ANNModelError):
        build_ann_model(
            input_dim=5,
            task_type="regression",
            config={"optimizer": "unknown_optimizer"},
        )


def test_invalid_hidden_layers():
    with pytest.raises(ANNModelError):
        build_ann_model(
            input_dim=5,
            task_type="regression",
            config={"hidden_layers": [32, 0]},
        )


def test_model_contains_configuration():
    model = build_ann_model(
        input_dim=7,
        task_type="regression",
    )

    assert model.ann_config["model_type"] == "ANN"
    assert model.ann_config["framework"] == "TensorFlow/Keras"
    assert model.ann_config["input_dim"] == 7