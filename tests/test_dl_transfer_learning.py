
import numpy as np
import pytest
import tensorflow as tf

from dl_engine.transfer_learning import (
    TransferLearningBuilder,
    TransferLearningError,
    ApplicationPreprocessing,
    build_transfer_model,
)


@pytest.fixture
def builder():
    return TransferLearningBuilder()


def build_model(
    builder,
    architecture="MobileNetV2",
    num_classes=3,
    task_type="multiclass_classification",
    **kwargs,
):
    return builder.build_model(
        architecture=architecture,
        image_size=64,
        channels=3,
        task_type=task_type,
        num_classes=num_classes,
        weights=None,
        **kwargs,
    )


def get_base_model(model, architecture="mobilenetv2"):
    """Find the nested pretrained application model."""
    for layer in model.layers:
        if layer.name.lower().startswith(architecture.lower()):
            return layer

    raise AssertionError(
        f"Base model for {architecture} was not found. "
        f"Available layers: {[layer.name for layer in model.layers]}"
    )


# 1. Supported architectures
@pytest.mark.parametrize(
    "architecture",
    ["MobileNetV2", "EfficientNetB0", "ResNet50"],
)
def test_supported_architectures(builder, architecture):
    model = build_model(builder, architecture=architecture)

    assert isinstance(model, tf.keras.Model)
    assert model.input_shape == (None, 64, 64, 3)
    assert model.output_shape == (None, 3)


# 2. Binary classification
def test_binary_classification(builder):
    model = build_model(
        builder,
        num_classes=2,
        task_type="binary_classification",
    )

    assert model.output_shape == (None, 1)
    assert model.loss == "binary_crossentropy"


# 3. Multiclass classification
def test_multiclass_classification(builder):
    model = build_model(
        builder,
        num_classes=5,
        task_type="multiclass_classification",
    )

    assert model.output_shape == (None, 5)
    assert model.loss == "sparse_categorical_crossentropy"


# 4. Model prediction
def test_model_prediction(builder):
    model = build_model(builder)

    images = np.random.rand(
        2, 64, 64, 3
    ).astype(np.float32)

    predictions = model.predict(images, verbose=0)

    assert predictions.shape == (2, 3)
    assert np.all(np.isfinite(predictions))


# 5. Base model frozen by default
def test_base_model_frozen(builder):
    model = build_model(builder, freeze_base=True)

    base_model = get_base_model(model)

    assert base_model.trainable is False
    assert len(base_model.trainable_variables) == 0


# 6. Fine tuning
def test_fine_tuning(builder):
    model = build_model(
        builder,
        freeze_base=False,
        fine_tune=True,
    )

    base_model = get_base_model(model)

    assert base_model.trainable is True
    assert len(base_model.trainable_variables) > 0


# 7. Invalid architecture
def test_invalid_architecture(builder):
    with pytest.raises(TransferLearningError):
        build_model(
            builder,
            architecture="UnknownModel",
        )


# 8. Invalid number of classes
@pytest.mark.parametrize(
    "num_classes",
    [0, 1, -1],
)
def test_invalid_num_classes(builder, num_classes):
    with pytest.raises(TransferLearningError):
        build_model(
            builder,
            num_classes=num_classes,
        )


# 9. Invalid image sizes
@pytest.mark.parametrize(
    "image_size",
    [8, 16, 31, 2049],
)
def test_invalid_image_size(builder, image_size):
    with pytest.raises(TransferLearningError):
        builder.build_model(
            architecture="MobileNetV2",
            image_size=image_size,
            channels=3,
            task_type="multiclass_classification",
            num_classes=3,
            weights=None,
        )


# 10. Invalid channels
@pytest.mark.parametrize(
    "channels",
    [1, 2, 4, 0],
)
def test_invalid_channels(builder, channels):
    with pytest.raises(TransferLearningError):
        builder.build_model(
            architecture="MobileNetV2",
            image_size=64,
            channels=channels,
            task_type="multiclass_classification",
            num_classes=3,
            weights=None,
        )


# 11. Invalid dropout
@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 1.5],
)
def test_invalid_dropout(builder, dropout):
    with pytest.raises(TransferLearningError):
        build_model(
            builder,
            config={"dropout": dropout},
        )


# 12. Invalid optimizer
def test_invalid_optimizer(builder):
    with pytest.raises(TransferLearningError):
        build_model(
            builder,
            config={"optimizer": "invalid_optimizer"},
        )


# 13. Transfer learning metadata
def test_transfer_learning_metadata(builder):
    model = build_model(
        builder,
        num_classes=4,
    )

    assert hasattr(model, "transfer_config")

    config = model.transfer_config

    assert config["architecture"] == "mobilenetv2"
    assert config["num_classes"] == 4


# 14. Custom learning rate
def test_custom_learning_rate(builder):
    model = build_model(
        builder,
        config={"learning_rate": 0.001},
    )

    assert isinstance(
        model.optimizer,
        tf.keras.optimizers.Optimizer,
    )


# 15. Custom dense units
def test_custom_dense_units(builder):
    model = build_model(
        builder,
        config={"dense_units": 128},
    )

    assert isinstance(model, tf.keras.Model)
    assert model.output_shape == (None, 3)


# 16. Convenience function
def test_build_transfer_model():
    model = build_transfer_model(
        architecture="MobileNetV2",
        image_size=64,
        channels=3,
        task_type="multiclass_classification",
        num_classes=3,
        weights=None,
    )

    assert isinstance(model, tf.keras.Model)
    assert model.output_shape == (None, 3)


# 17. Model compilation
def test_model_is_compiled(builder):
    model = build_model(builder)

    assert model.optimizer is not None
    assert model.loss is not None


# 18. Application preprocessing
@pytest.mark.parametrize(
    "architecture",
    ["mobilenetv2", "efficientnetb0", "resnet50"],
)
def test_application_preprocessing(architecture):
    layer = ApplicationPreprocessing(
        architecture=architecture
    )

    images = tf.random.uniform(
        (2, 64, 64, 3),
        minval=0.0,
        maxval=1.0,
    )

    output = layer(images)

    assert output.shape == images.shape
    assert bool(
        tf.reduce_all(
            tf.math.is_finite(output)
        ).numpy()
    )


# 19. Invalid preprocessing architecture
def test_invalid_preprocessing_architecture():
    layer = ApplicationPreprocessing(
        architecture="unknownmodel"
    )

    images = tf.random.uniform(
        (1, 64, 64, 3)
    )

    with pytest.raises(TransferLearningError):
        layer(images)


# 20. Invalid fine-tuning configuration
def test_invalid_fine_tuning_configuration(builder):
    with pytest.raises(TransferLearningError):
        builder.build_model(
            architecture="MobileNetV2",
            image_size=64,
            channels=3,
            task_type="multiclass_classification",
            num_classes=3,
            weights=None,
            freeze_base=True,
            fine_tune=True,
            fine_tune_at=1,
        )


# 21. Invalid config type
def test_invalid_config_type(builder):
    with pytest.raises(TransferLearningError):
        build_model(
            builder,
            config="invalid",
        )


# 22. Invalid weights
def test_invalid_weights(builder):
    with pytest.raises(TransferLearningError):
        builder.build_model(
            architecture="MobileNetV2",
            image_size=64,
            channels=3,
            task_type="multiclass_classification",
            num_classes=3,
            weights="invalid_weights",
        )
