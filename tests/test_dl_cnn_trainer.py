import numpy as np
import pytest

from dl_engine.cnn_trainer import (
    CNNModelBuilder,
    CNNModelError,
    build_cnn_model,
)


def test_build_binary_cnn():
    model = build_cnn_model(
        image_size=(32, 32),
        task_type="binary_classification",
        num_classes=2,
    )
    assert model.input_shape == (None, 32, 32, 3)
    assert model.output_shape == (None, 1)
    assert model.loss == "binary_crossentropy"


def test_build_multiclass_cnn():
    model = build_cnn_model(
        image_size=(32, 32),
        task_type="multiclass_classification",
        num_classes=4,
    )
    assert model.output_shape == (None, 4)
    assert model.loss == "sparse_categorical_crossentropy"


def test_grayscale_cnn():
    model = build_cnn_model(
        image_size=(32, 32),
        channels=1,
        task_type="binary_classification",
        num_classes=2,
    )
    assert model.input_shape == (None, 32, 32, 1)


def test_rectangular_image():
    model = build_cnn_model(
        image_size=(32, 48),
        task_type="binary_classification",
        num_classes=2,
    )
    assert model.input_shape == (None, 32, 48, 3)


def test_custom_filters():
    model = build_cnn_model(
        image_size=(32, 32),
        task_type="binary_classification",
        num_classes=2,
        config={"filters": [8, 16]},
    )
    assert model.cnn_config["filters"] == [8, 16]


def test_custom_dropout():
    model = build_cnn_model(
        image_size=32,
        task_type="binary_classification",
        num_classes=2,
        config={"dropout": 0.1, "dense_dropout": 0.2},
    )
    assert model.cnn_config["dropout"] == 0.1
    assert model.cnn_config["dense_dropout"] == 0.2


def test_augmentation_can_be_disabled():
    model = build_cnn_model(
        image_size=32,
        task_type="binary_classification",
        num_classes=2,
        config={"augmentation": False},
    )
    assert model.cnn_config["augmentation"] is False


def test_batch_normalization_can_be_disabled():
    model = build_cnn_model(
        image_size=32,
        task_type="binary_classification",
        num_classes=2,
        config={"batch_normalization": False},
    )
    assert model.cnn_config["batch_normalization"] is False


def test_automatic_filters():
    filters = CNNModelBuilder.get_default_filters((128, 128), 1000)
    assert filters == [16, 32, 64]


def test_small_dataset_uses_smaller_architecture():
    filters = CNNModelBuilder.get_default_filters((128, 128), 100)
    assert len(filters) == 2


def test_model_can_train_binary():
    model = build_cnn_model(
        image_size=32,
        task_type="binary_classification",
        num_classes=2,
        config={"filters": [8], "augmentation": False},
    )
    x = np.random.random((8, 32, 32, 3)).astype("float32")
    y = np.random.randint(0, 2, (8, 1)).astype("float32")

    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    assert "loss" in history.history


def test_model_can_train_multiclass():
    model = build_cnn_model(
        image_size=32,
        task_type="multiclass_classification",
        num_classes=3,
        config={"filters": [8], "augmentation": False},
    )
    x = np.random.random((9, 32, 32, 3)).astype("float32")
    y = np.random.randint(0, 3, (9,)).astype("int32")

    history = model.fit(x, y, epochs=1, batch_size=3, verbose=0)
    assert "loss" in history.history


def test_invalid_image_size():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=(8, 8),
            task_type="binary_classification",
            num_classes=2,
        )


def test_invalid_channels():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=32,
            channels=4,
            task_type="binary_classification",
            num_classes=2,
        )


def test_invalid_num_classes():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=32,
            task_type="multiclass_classification",
            num_classes=2,
        )


def test_invalid_dropout():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=32,
            task_type="binary_classification",
            num_classes=2,
            config={"dropout": 1.0},
        )


def test_invalid_filters():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=32,
            task_type="binary_classification",
            num_classes=2,
            config={"filters": [8, 0]},
        )


def test_invalid_optimizer():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=32,
            task_type="binary_classification",
            num_classes=2,
            config={"optimizer": "invalid"},
        )


def test_too_many_pooling_blocks():
    with pytest.raises(CNNModelError):
        build_cnn_model(
            image_size=16,
            task_type="binary_classification",
            num_classes=2,
            config={"filters": [8, 16, 32, 64, 128]},
        )


def test_model_configuration():
    model = build_cnn_model(
        image_size=(64, 64),
        task_type="binary_classification",
        num_classes=2,
    )
    assert model.cnn_config["model_type"] == "CNN"
    assert model.cnn_config["framework"] == "TensorFlow/Keras"
    assert model.cnn_config["input_pixel_range"] == [0, 1]