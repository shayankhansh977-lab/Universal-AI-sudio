from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cv_engine.prediction_engine import CVPredictionEngine


class FakeBoxes:
    xyxy = [[10, 20, 100, 120]]
    conf = [0.95]
    cls = [0]


class FakeResult:
    boxes = FakeBoxes()
    names = {0: "person"}

    def plot(self):
        return np.zeros((100, 200, 3), dtype=np.uint8)


class FakeModel:
    names = {0: "person"}

    def predict(self, **kwargs):
        return [FakeResult()]


@pytest.fixture
def engine():
    instance = CVPredictionEngine(device="cpu")
    instance.set_model(
        FakeModel(),
        task="object_detection",
    )
    return instance


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "test_image.jpg"
    Image.new("RGB", (1280, 720), "white").save(path)
    return path


def test_engine_initialization():
    engine = CVPredictionEngine()

    assert engine.device == "cpu"
    assert engine.model is None


def test_set_model(engine):
    assert engine.model is not None
    assert engine.task == "object_detection"


def test_task_alias():
    engine = CVPredictionEngine()

    result = engine.set_model(
        FakeModel(),
        "detection",
    )

    assert result["task"] == "object_detection"


def test_unsupported_task():
    engine = CVPredictionEngine()

    with pytest.raises(ValueError):
        engine.set_model(FakeModel(), "unknown")


def test_prediction_without_model():
    engine = CVPredictionEngine()

    with pytest.raises(RuntimeError):
        engine.predict_image("missing.jpg")


def test_predict_image(engine, image_file):
    result = engine.predict_image(image_file)

    assert result["success"] is True
    assert result["task"] == "object_detection"
    assert result["image_width"] == 1280
    assert result["image_height"] == 720
    assert result["detections_count"] == 1
    assert result["detections"][0]["label"] == "person"


def test_predict_image_from_pil(engine):
    image = Image.new("RGB", (400, 300))

    result = engine.predict_image(image)

    assert result["image_width"] == 400
    assert result["image_height"] == 300


def test_predict_image_saves_annotation(engine, image_file, tmp_path):
    output = tmp_path / "results" / "annotated.jpg"

    result = engine.predict_image(
        image_file,
        output_path=output,
    )

    assert result["annotated_image_path"] == str(output)
    assert output.exists()


def test_predict_invalid_confidence(engine, image_file):
    with pytest.raises(ValueError):
        engine.predict_image(image_file, confidence=1.5)


def test_predict_invalid_image_size(engine, image_file):
    with pytest.raises(ValueError):
        engine.predict_image(image_file, image_size=0)


def test_predict_missing_image(engine, tmp_path):
    with pytest.raises(FileNotFoundError):
        engine.predict_image(tmp_path / "missing.jpg")


def test_detection_result_extraction():
    result = FakeResult()

    detections = CVPredictionEngine._extract_detection_results(result)

    assert len(detections) == 1
    assert detections[0]["class_id"] == 0
    assert detections[0]["label"] == "person"
    assert detections[0]["confidence"] == pytest.approx(0.95)
    assert detections[0]["bbox"] == [10.0, 20.0, 100.0, 120.0]


def test_letterbox_preserves_aspect_ratio():
    image = Image.new("RGB", (400, 200), "white")

    result = CVPredictionEngine._letterbox_image(image, 224)

    assert result.size == (224, 224)

    # The image itself should be resized to 224 x 112,
    # with padding above and below.
    assert result.getpixel((112, 10)) == (114, 114, 114)
    assert result.getpixel((112, 112)) == (255, 255, 255)


def test_model_names():
    engine = CVPredictionEngine()
    engine.set_model(FakeModel(), "object_detection")

    assert engine.class_names == ["person"]


def test_exported_image_has_original_dimensions(engine, image_file, tmp_path):
    output = tmp_path / "annotated.png"

    engine.predict_image(image_file, output_path=output)

    with Image.open(output) as annotated:
        assert annotated.size == (200, 100)


def test_classification_task_rejects_detection_method():
    engine = CVPredictionEngine()
    engine.set_model(FakeModel(), "classification")

    with pytest.raises(ValueError):
        engine.predict_image(
            Image.new("RGB", (100, 100)),
        )


def test_predict_classification_requires_model():
    engine = CVPredictionEngine()

    with pytest.raises(RuntimeError):
        engine.predict_classification(
            Image.new("RGB", (100, 100)),
        )


def test_predict_classification_invalid_top_k():
    engine = CVPredictionEngine()

    with pytest.raises(ValueError):
        engine.predict_classification(
            Image.new("RGB", (100, 100)),
            model=FakeModel(),
            top_k=0,
        )


def test_video_invalid_path(engine, tmp_path):
    pytest.importorskip("cv2")

    with pytest.raises(FileNotFoundError):
        engine.predict_video(
            tmp_path / "missing.mp4",
            tmp_path / "output.mp4",
        )


def test_video_invalid_frame_skip(engine, tmp_path):
    pytest.importorskip("cv2")

    with pytest.raises(ValueError):
        engine.predict_video(
            tmp_path / "missing.mp4",
            tmp_path / "output.mp4",
            frame_skip=0,
        )


def test_classification_letterbox_size():
    image = Image.new("RGB", (1600, 900))

    prepared = CVPredictionEngine._letterbox_image(image, 224)

    assert prepared.size == (224, 224)


def test_invalid_confidence_values():
    with pytest.raises(ValueError):
        CVPredictionEngine._validate_confidence(-0.1)

    with pytest.raises(ValueError):
        CVPredictionEngine._validate_confidence(1.1)


def test_invalid_image_size_values():
    with pytest.raises(ValueError):
        CVPredictionEngine._validate_image_size(-10)

    with pytest.raises(ValueError):
        CVPredictionEngine._validate_image_size(0)