
from pathlib import Path

import pytest

from cv_engine.auto_annotator import AutoAnnotator


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self):
        self.xywhn = FakeTensor([
            [0.5, 0.5, 0.4, 0.3],
            [0.3, 0.3, 0.2, 0.2]
        ])
        self.cls = FakeTensor([0, 1])
        self.conf = FakeTensor([0.95, 0.82])


class FakeResult:
    def __init__(self):
        self.boxes = FakeBoxes()


class FakeEmptyResult:
    boxes = None


class FakeModel:
    names = {
        0: "person",
        1: "car"
    }

    def __init__(self, results=None):
        self.results = results if results is not None else [FakeResult()]
        self.last_args = None

    def predict(self, **kwargs):
        self.last_args = kwargs
        return self.results


def create_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake image")


def test_model_injection():
    annotator = AutoAnnotator()
    fake_model = FakeModel()

    annotator.model = fake_model
    annotator.class_names = fake_model.names

    assert annotator.load_model() is fake_model


def test_extract_detections():
    annotator = AutoAnnotator()
    annotator.class_names = {0: "person", 1: "car"}

    detections = annotator._extract_detections(FakeResult())

    assert len(detections) == 2
    assert detections[0]["class_name"] == "person"
    assert detections[1]["class_name"] == "car"
    assert detections[0]["confidence"] == 0.95


def test_annotate_image(tmp_path):
    image_path = tmp_path / "image.jpg"
    create_image(image_path)

    annotator = AutoAnnotator()
    annotator.model = FakeModel()
    annotator.class_names = annotator.model.names

    result = annotator.annotate_image(image_path)

    assert result["success"] is True
    assert result["total_detections"] == 2
    assert result["annotation_summary"]["bounding_boxes"] == 2


def test_annotate_image_saves_yolo_file(tmp_path):
    image_path = tmp_path / "image.jpg"
    output_dir = tmp_path / "labels"

    create_image(image_path)

    annotator = AutoAnnotator()
    annotator.model = FakeModel()
    annotator.class_names = annotator.model.names

    result = annotator.annotate_image(
        image_path,
        output_dir=output_dir
    )

    label_path = Path(result["label_path"])

    assert label_path.exists()
    assert len(label_path.read_text().strip().splitlines()) == 2


def test_empty_detections(tmp_path):
    image_path = tmp_path / "empty.jpg"
    create_image(image_path)

    annotator = AutoAnnotator()
    annotator.model = FakeModel([FakeEmptyResult()])

    result = annotator.annotate_image(
        image_path,
        output_dir=tmp_path / "labels"
    )

    assert result["total_detections"] == 0
    assert Path(result["label_path"]).exists()
    assert Path(result["label_path"]).read_text() == ""


def test_invalid_image_path(tmp_path):
    annotator = AutoAnnotator()
    annotator.model = FakeModel()

    with pytest.raises(FileNotFoundError):
        annotator.annotate_image(tmp_path / "missing.jpg")


def test_unsupported_image_format(tmp_path):
    image_path = tmp_path / "document.pdf"
    image_path.write_bytes(b"test")

    annotator = AutoAnnotator()
    annotator.model = FakeModel()

    with pytest.raises(ValueError):
        annotator.annotate_image(image_path)


def test_invalid_confidence(tmp_path):
    image_path = tmp_path / "image.jpg"
    create_image(image_path)

    annotator = AutoAnnotator()
    annotator.model = FakeModel()

    with pytest.raises(ValueError):
        annotator.annotate_image(image_path, confidence=1.5)


def test_annotate_dataset(tmp_path):
    dataset = tmp_path / "dataset"
    output = tmp_path / "annotations"

    create_image(dataset / "train" / "image1.jpg")
    create_image(dataset / "train" / "image2.png")
    create_image(dataset / "val" / "image3.jpg")

    annotator = AutoAnnotator()
    annotator.model = FakeModel()
    annotator.class_names = annotator.model.names

    result = annotator.annotate_dataset(
        dataset_path=dataset,
        output_dir=output
    )

    assert result["total_images"] == 3
    assert result["processed_images"] == 3
    assert result["failed_images"] == 0
    assert result["total_detections"] == 6

    assert (output / "train" / "image1.txt").exists()
    assert (output / "train" / "image2.txt").exists()
    assert (output / "val" / "image3.txt").exists()


def test_empty_dataset(tmp_path):
    dataset = tmp_path / "empty"
    dataset.mkdir()

    annotator = AutoAnnotator()

    with pytest.raises(ValueError):
        annotator.annotate_dataset(
            dataset,
            tmp_path / "output"
        )
