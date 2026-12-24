
import numpy as np
import pytest
import tensorflow as tf

from pathlib import Path

from dl_engine.trainer import (
    TrainingError,
    TrainingResult,
    DeepLearningTrainer,
    ModelTrainer,
    train_model,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def trainer():
    return DeepLearningTrainer(
        default_epochs=3,
        default_batch_size=8,
        early_stopping_patience=2,
        reduce_lr_patience=1,
        verbose=0,
    )


@pytest.fixture
def classification_data():
    np.random.seed(42)

    X = np.random.rand(64, 10).astype(np.float32)

    y = (
        (X[:, 0] + X[:, 1] > 1.0)
        .astype(np.int32)
    )

    return X, y


@pytest.fixture
def validation_data(classification_data):
    X, y = classification_data

    return (
        X[:48],
        y[:48],
        X[48:],
        y[48:],
    )


@pytest.fixture
def compiled_model():
    inputs = tf.keras.Input(shape=(10,))

    x = tf.keras.layers.Dense(
        16,
        activation="relu",
    )(inputs)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


@pytest.fixture
def multiclass_model():
    inputs = tf.keras.Input(shape=(10,))

    x = tf.keras.layers.Dense(
        16,
        activation="relu",
    )(inputs)

    outputs = tf.keras.layers.Dense(
        3,
        activation="softmax",
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# 1. INITIALIZATION
# ============================================================

def test_trainer_initialization():
    trainer = DeepLearningTrainer()

    assert trainer.default_epochs == 30
    assert trainer.default_batch_size == 32
    assert trainer.early_stopping_patience == 7


def test_custom_trainer_initialization():
    trainer = DeepLearningTrainer(
        default_epochs=10,
        default_batch_size=16,
        early_stopping_patience=3,
        verbose=0,
    )

    assert trainer.default_epochs == 10
    assert trainer.default_batch_size == 16
    assert trainer.early_stopping_patience == 3


def test_model_trainer_alias():
    trainer = ModelTrainer(
        default_epochs=2,
        verbose=0,
    )

    assert isinstance(trainer, DeepLearningTrainer)


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "kwargs",
    [
        {"default_epochs": 0},
        {"default_epochs": -1},
        {"default_epochs": True},
        {"default_batch_size": 0},
        {"default_batch_size": -1},
        {"default_batch_size": True},
        {"early_stopping_patience": -1},
        {"early_stopping_patience": True},
        {"reduce_lr_patience": -1},
        {"reduce_lr_patience": True},
        {"reduce_lr_factor": 0},
        {"reduce_lr_factor": 1},
        {"reduce_lr_factor": 1.5},
        {"min_learning_rate": 0},
        {"min_delta": -0.1},
        {"verbose": 3},
    ],
)
def test_invalid_trainer_configuration(kwargs):
    with pytest.raises(TrainingError):
        DeepLearningTrainer(**kwargs)


# ============================================================
# 3. MODEL VALIDATION
# ============================================================

def test_invalid_model_type(trainer, classification_data):
    X, y = classification_data

    with pytest.raises(TrainingError):
        trainer.train(
            model="not_a_model",
            train_data=X,
            train_labels=y,
        )


def test_uncompiled_model(trainer, classification_data):
    X, y = classification_data

    inputs = tf.keras.Input(shape=(10,))
    outputs = tf.keras.layers.Dense(1)(inputs)

    model = tf.keras.Model(inputs, outputs)

    with pytest.raises(TrainingError):
        trainer.train(
            model=model,
            train_data=X,
            train_labels=y,
        )


# ============================================================
# 4. DATA VALIDATION
# ============================================================

def test_none_training_data(trainer, compiled_model):
    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=None,
        )


def test_mismatched_training_samples(trainer, compiled_model):
    X = np.random.rand(20, 10).astype(np.float32)
    y = np.random.randint(0, 2, size=10)

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
        )


def test_empty_training_data(trainer, compiled_model):
    X = np.empty((0, 10), dtype=np.float32)
    y = np.empty((0,), dtype=np.int32)

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
        )


def test_mismatched_validation_samples(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
            validation_data=(X[:10], y[:5]),
        )


def test_invalid_validation_data_length(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
            validation_data=(X, y, X, y),
        )


# ============================================================
# 5. BASIC TRAINING
# ============================================================

def test_basic_model_training(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=2,
        batch_size=8,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert isinstance(result, TrainingResult)
    assert isinstance(result.model, tf.keras.Model)
    assert result.epochs_completed == 2
    assert "loss" in result.history
    assert len(result.history["loss"]) == 2


def test_training_returns_metrics(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=2,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert "loss" in result.final_metrics
    assert "accuracy" in result.final_metrics
    assert result.loss is not None
    assert result.accuracy is not None


def test_training_time_is_recorded(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=1,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert result.training_time_seconds >= 0


# ============================================================
# 6. VALIDATION TRAINING
# ============================================================

def test_training_with_validation_data(
    trainer,
    compiled_model,
    validation_data,
):
    X_train, y_train, X_val, y_val = validation_data

    result = trainer.train(
        model=compiled_model,
        train_data=X_train,
        train_labels=y_train,
        validation_data=(X_val, y_val),
        epochs=2,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert "val_loss" in result.history
    assert "val_accuracy" in result.history
    assert result.val_loss is not None
    assert result.val_accuracy is not None


def test_training_with_validation_split(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        validation_split=0.2,
        epochs=2,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert "val_loss" in result.history


def test_validation_data_and_split_conflict(
    trainer,
    compiled_model,
    validation_data,
):
    X_train, y_train, X_val, y_val = validation_data

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X_train,
            train_labels=y_train,
            validation_data=(X_val, y_val),
            validation_split=0.2,
        )


def test_dataset_validation_split_not_supported(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    dataset = tf.data.Dataset.from_tensor_slices(
        (X, y)
    ).batch(8)

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=dataset,
            validation_split=0.2,
        )


# ============================================================
# 7. EARLY STOPPING
# ============================================================

def test_early_stopping_callback_created(trainer):
    callbacks, early_stopping, checkpoint, path = (
        trainer._build_callbacks(
            monitor="val_loss",
            early_stopping=True,
            reduce_lr=False,
            save_best_model=False,
        )
    )

    assert early_stopping is not None
    assert isinstance(
        early_stopping,
        tf.keras.callbacks.EarlyStopping,
    )


def test_early_stopping_can_be_disabled(trainer):
    callbacks, early_stopping, checkpoint, path = (
        trainer._build_callbacks(
            monitor="loss",
            early_stopping=False,
            reduce_lr=False,
            save_best_model=False,
        )
    )

    assert early_stopping is None


# ============================================================
# 8. LEARNING RATE REDUCTION
# ============================================================

def test_reduce_lr_callback_created(trainer):
    callbacks, early_stopping, checkpoint, path = (
        trainer._build_callbacks(
            monitor="val_loss",
            early_stopping=False,
            reduce_lr=True,
            save_best_model=False,
        )
    )

    assert any(
        isinstance(
            callback,
            tf.keras.callbacks.ReduceLROnPlateau,
        )
        for callback in callbacks
    )


def test_reduce_lr_can_be_disabled(trainer):
    callbacks, early_stopping, checkpoint, path = (
        trainer._build_callbacks(
            monitor="loss",
            early_stopping=False,
            reduce_lr=False,
            save_best_model=False,
        )
    )

    assert not any(
        isinstance(
            callback,
            tf.keras.callbacks.ReduceLROnPlateau,
        )
        for callback in callbacks
    )


# ============================================================
# 9. MODEL CHECKPOINT
# ============================================================

def test_best_model_checkpoint_saved(
    trainer,
    compiled_model,
    classification_data,
    tmp_path,
):
    X, y = classification_data
    checkpoint = tmp_path / "best_model.keras"

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=2,
        checkpoint_path=checkpoint,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert result.checkpoint_path is not None
    assert Path(result.checkpoint_path).exists()
    assert Path(result.checkpoint_path).suffix == ".keras"

    loaded_model = tf.keras.models.load_model(
        result.checkpoint_path
    )

    assert isinstance(loaded_model, tf.keras.Model)


def test_checkpoint_directory_created(
    trainer,
    compiled_model,
    classification_data,
    tmp_path,
):
    X, y = classification_data

    checkpoint = (
        tmp_path / "nested" / "models" / "best.keras"
    )

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=1,
        checkpoint_path=checkpoint,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert Path(result.checkpoint_path).exists()


def test_checkpoint_without_path(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=1,
        early_stopping=False,
        reduce_lr=False,
        save_best_model=True,
        verbose=0,
    )

    assert result.checkpoint_path is None


# ============================================================
# 10. CUSTOM CALLBACKS
# ============================================================

def test_custom_callback_supported(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    custom_callback = tf.keras.callbacks.TerminateOnNaN()

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=1,
        callbacks=[custom_callback],
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert result.epochs_completed == 1


def test_invalid_custom_callback(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
            callbacks=["invalid_callback"],
            epochs=1,
            verbose=0,
        )


# ============================================================
# 11. TRAINING CONFIGURATION
# ============================================================

@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"epochs": -1},
        {"epochs": True},
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"verbose": 3},
        {"validation_split": -0.1},
        {"validation_split": 1.0},
        {"monitor": ""},
        {"mode": "invalid"},
    ],
)
def test_invalid_training_arguments(
    trainer,
    compiled_model,
    classification_data,
    kwargs,
):
    X, y = classification_data

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
            **kwargs,
        )


def test_validation_data_argument_is_accepted(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        validation_data=(X[:20], y[:20]),
        epochs=1,
        batch_size=8,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert isinstance(result, TrainingResult)
    assert result.val_loss is not None
    assert "val_loss" in result.history


# ============================================================
# 12. RESULT OBJECT
# ============================================================

def test_training_result_to_dict(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.train(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=1,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    output = result.to_dict()

    assert isinstance(output, dict)
    assert "history" in output
    assert "final_metrics" in output
    assert "epochs_completed" in output
    assert "training_time_seconds" in output


def test_best_epoch_is_recorded(
    trainer,
    compiled_model,
    validation_data,
):
    X_train, y_train, X_val, y_val = validation_data

    result = trainer.train(
        model=compiled_model,
        train_data=X_train,
        train_labels=y_train,
        validation_data=(X_val, y_val),
        epochs=3,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert result.best_epoch is not None
    assert 1 <= result.best_epoch <= 3


# ============================================================
# 13. MODEL INFORMATION
# ============================================================

def test_model_info_custom_model(trainer, compiled_model):
    info = trainer.get_model_info(compiled_model)

    assert info["model_type"] == "Custom Keras Model"
    assert info["framework"] == "TensorFlow/Keras"
    assert info["total_parameters"] > 0
    assert info["trainable_parameters"] > 0


def test_model_info_contains_shapes(trainer, compiled_model):
    info = trainer.get_model_info(compiled_model)

    assert info["input_shape"] is not None
    assert info["output_shape"] is not None


# ============================================================
# 14. MULTICLASS TRAINING
# ============================================================

def test_multiclass_training(trainer, multiclass_model):
    X = np.random.rand(48, 10).astype(np.float32)

    y = np.random.randint(
        0, 3, size=48
    ).astype(np.int32)

    result = trainer.train(
        model=multiclass_model,
        train_data=X,
        train_labels=y,
        epochs=2,
        batch_size=8,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert result.epochs_completed == 2
    assert result.loss is not None


# ============================================================
# 15. TFDATA DATASET TRAINING
# ============================================================

def test_tf_dataset_training(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    dataset = tf.data.Dataset.from_tensor_slices(
        (X, y)
    ).batch(8)

    result = trainer.train(
        model=compiled_model,
        train_data=dataset,
        epochs=2,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert result.epochs_completed == 2
    assert "loss" in result.history


# ============================================================
# 16. FIT ALIAS
# ============================================================

def test_fit_alias(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = trainer.fit(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=1,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert isinstance(result, TrainingResult)
    assert result.epochs_completed == 1


# ============================================================
# 17. CONVENIENCE FUNCTION
# ============================================================

def test_train_model_function(
    compiled_model,
    classification_data,
):
    X, y = classification_data

    result = train_model(
        model=compiled_model,
        train_data=X,
        train_labels=y,
        epochs=2,
        batch_size=8,
        early_stopping=False,
        reduce_lr=False,
        verbose=0,
    )

    assert isinstance(result, TrainingResult)
    assert result.epochs_completed == 2


# ============================================================
# 18. TRAINING FAILURE HANDLING
# ============================================================

def test_training_failure_raises_training_error(
    trainer,
    compiled_model,
    classification_data,
):
    X, y = classification_data

    with pytest.raises(TrainingError):
        trainer.train(
            model=compiled_model,
            train_data=X,
            train_labels=y,
            epochs=1,
            unsupported_training_argument=True,
            verbose=0,
        )
