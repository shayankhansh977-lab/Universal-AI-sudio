
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from ultralytics import YOLO

from cv_engine.prediction_engine import CVPredictionEngine


@pytest.mark.integration
def test_real_custom_model_image_and_video_prediction(tmp_path):
    """Train YOLO and verify real image and video predictions."""

    # --------------------------------------------------
    # 1. Create a small YOLO dataset
    # --------------------------------------------------
    dataset_dir = tmp_path / "dataset"

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(
            parents=True,
            exist_ok=True,
        )
        (dataset_dir / "labels" / split).mkdir(
            parents=True,
            exist_ok=True,
        )

    for split, count in (("train", 3), ("val", 2)):
        for index in range(count):
            image = np.zeros((160, 160, 3), dtype=np.uint8)

            x1 = 30 + index * 5
            y1 = 35
            x2 = 115 + index * 5
            y2 = 125

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                -1,
            )

            image_path = (
                dataset_dir / "images" / split /
                f"sample_{index}.jpg"
            )

            assert cv2.imwrite(str(image_path), image)

            x_center = ((x1 + x2) / 2) / 160
            y_center = ((y1 + y2) / 2) / 160
            width = (x2 - x1) / 160
            height = (y2 - y1) / 160

            label_path = (
                dataset_dir / "labels" / split /
                f"sample_{index}.txt"
            )

            label_path.write_text(
                f"0 {x_center} {y_center} {width} {height}\n",
                encoding="utf-8",
            )

    data_yaml = dataset_dir / "data.yaml"

    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": ["custom_object"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------
    # 2. Train actual YOLO model
    # --------------------------------------------------
    training_model = YOLO("yolo11n.pt")

    training_result = training_model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=160,
        batch=1,
        device="cpu",
        workers=0,
        project=str(tmp_path / "training"),
        name="prediction_test",
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    best_model_path = (
        Path(training_result.save_dir)
        / "weights"
        / "best.pt"
    )

    assert best_model_path.exists()
    assert best_model_path.stat().st_size > 0

    # --------------------------------------------------
    # 3. Load custom model in CVPredictionEngine
    # --------------------------------------------------
    engine = CVPredictionEngine(device="cpu")

    load_result = engine.load_model(
        model_path=best_model_path,
        task="object_detection",
        class_names=["custom_object"],
    )

    assert load_result["success"] is True
    assert engine.task == "object_detection"
    assert engine.class_names == ["custom_object"]

    # --------------------------------------------------
    # 4. Test image prediction at different resolutions
    # --------------------------------------------------
    image_dimensions = [
        (480, 240),
        (640, 360),
    ]

    for index, (width, height) in enumerate(image_dimensions):
        image = np.zeros((height, width, 3), dtype=np.uint8)

        cv2.rectangle(
            image,
            (width // 4, height // 4),
            (3 * width // 4, 3 * height // 4),
            (255, 255, 255),
            -1,
        )

        image_path = tmp_path / f"input_{index}.jpg"

        assert cv2.imwrite(str(image_path), image)

        annotated_path = tmp_path / f"annotated_{index}.jpg"

        image_result = engine.predict_image(
            image=image_path,
            confidence=0.10,
            image_size=160,
            output_path=annotated_path,
        )

        assert image_result["success"] is True
        assert image_result["task"] == "object_detection"
        assert image_result["image_width"] == width
        assert image_result["image_height"] == height
        assert isinstance(image_result["detections"], list)
        assert image_result["detections_count"] == len(
            image_result["detections"]
        )

        assert annotated_path.exists()
        assert annotated_path.stat().st_size > 0

        annotated_image = cv2.imread(str(annotated_path))

        assert annotated_image is not None
        assert annotated_image.shape[:2] == (height, width)

    # --------------------------------------------------
    # 5. Generate a test video with a different resolution
    # --------------------------------------------------
    video_width = 320
    video_height = 240
    video_fps = 30

    input_video = tmp_path / "input_video.mp4"

    writer = cv2.VideoWriter(
        str(input_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (video_width, video_height),
    )

    assert writer.isOpened(), "Could not create test video."

    try:
        for frame_index in range(6):
            frame = np.zeros(
                (video_height, video_width, 3),
                dtype=np.uint8,
            )

            x = 40 + frame_index * 15

            cv2.rectangle(
                frame,
                (x, 50),
                (x + 90, 180),
                (255, 255, 255),
                -1,
            )

            writer.write(frame)
    finally:
        writer.release()

    assert input_video.exists()
    assert input_video.stat().st_size > 0

    # --------------------------------------------------
    # 6. Run actual video prediction
    # --------------------------------------------------
    output_video = tmp_path / "annotated_video.mp4"

    video_result = engine.predict_video(
        video_path=input_video,
        output_path=output_video,
        confidence=0.10,
        image_size=160,
        frame_skip=2,
    )

    assert video_result["success"] is True
    assert video_result["task"] == "object_detection"
    assert video_result["input_width"] == video_width
    assert video_result["input_height"] == video_height
    assert video_result["frames_processed"] == 3
    assert video_result["total_detections"] >= 0
    assert video_result["output_exists"] is True

    assert output_video.exists()
    assert output_video.stat().st_size > 0

    # --------------------------------------------------
    # 7. Verify exported video resolution and frames
    # --------------------------------------------------
    capture = cv2.VideoCapture(str(output_video))

    assert capture.isOpened()

    try:
        output_width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        output_height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        output_frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        assert output_width == video_width
        assert output_height == video_height
        assert output_frame_count == 3

        success, output_frame = capture.read()

        assert success
        assert output_frame is not None
        assert output_frame.shape[:2] == (
            video_height,
            video_width,
        )
    finally:
        capture.release()

    print("\nReal image and video prediction successful!")
    print("Trained model:", best_model_path)
    print("Image resolutions tested:", image_dimensions)
    print("Video resolution:", f"{video_width}x{video_height}")
    print("Video frames processed:", video_result["frames_processed"])
    print("Video output:", output_video)
