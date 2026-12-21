
from pathlib import Path
from typing import Optional, Any

import numpy as np
from PIL import Image, ImageOps


class CVPredictionEngine:
    """Run image and video predictions using trained CV models."""

    DETECTION_TASKS = {
        "object_detection",
        "segmentation",
        "object_tracking",
    }

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = None
        self.model_path = None
        self.task = None
        self.class_names = []

    @staticmethod
    def _normalize_task(task: str) -> str:
        aliases = {
            "detection": "object_detection",
            "image_detection": "object_detection",
            "image_classification": "classification",
            "image_segmentation": "segmentation",
            "tracking": "object_tracking",
            "video_detection": "object_detection",
        }

        task = str(task).strip().lower()
        task = aliases.get(task, task)

        allowed = {
            "classification",
            "object_detection",
            "segmentation",
            "object_tracking",
            "video_classification",
        }

        if task not in allowed:
            raise ValueError(f"Unsupported prediction task: {task}")

        return task

    def _read_model_names(self):
        """Read class names from a loaded model."""
        names = getattr(self.model, "names", [])

        if isinstance(names, dict):
            return [
                str(names[key])
                for key in sorted(names)
            ]

        if isinstance(names, (list, tuple)):
            return [str(name) for name in names]

        return []

    def load_model(
        self,
        model_path: str | Path,
        task: str = "object_detection",
        class_names: Optional[list] = None,
    ):
        """Load an Ultralytics model."""
        task = self._normalize_task(task)
        path = Path(model_path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        if task not in self.DETECTION_TASKS:
            raise ValueError(
                "Automatic loading currently supports Ultralytics "
                "detection, segmentation and tracking models. "
                "For classification, pass a loaded model to "
                "predict_classification."
            )

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError(
                "Ultralytics is required. Install using: "
                "pip install ultralytics"
            ) from error

        self.model = YOLO(str(path))
        self.model_path = str(path)
        self.task = task

        self.class_names = (
            list(class_names)
            if class_names is not None
            else self._read_model_names()
        )

        return {
            "success": True,
            "model_path": self.model_path,
            "task": self.task,
            "class_names": self.class_names,
        }

    def set_model(
        self,
        model: Any,
        task: str,
        class_names: Optional[list] = None,
    ):
        """Set an already-loaded model."""
        self.model = model
        self.task = self._normalize_task(task)

        # FIX: Automatically read class names from the model.
        self.class_names = (
            list(class_names)
            if class_names is not None
            else self._read_model_names()
        )

        return {
            "success": True,
            "task": self.task,
            "class_names": self.class_names,
        }

    @staticmethod
    def _validate_confidence(confidence: float):
        if not isinstance(confidence, (int, float)):
            raise ValueError("Confidence must be a number.")

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

    @staticmethod
    def _validate_image_size(image_size: int):
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("Image size must be a positive integer.")

    @staticmethod
    def _open_image(image: Any) -> Image.Image:
        if isinstance(image, Image.Image):
            return ImageOps.exif_transpose(image).convert("RGB")

        path = Path(image)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        try:
            with Image.open(path) as img:
                return ImageOps.exif_transpose(img).convert("RGB")
        except Exception as error:
            raise ValueError(f"Could not read image: {error}") from error

    @staticmethod
    def _letterbox_image(
        image: Image.Image,
        image_size: int,
        fill=(114, 114, 114),
    ) -> Image.Image:
        """Resize while preserving aspect ratio and pad to a square."""
        image = image.copy()
        image.thumbnail(
            (image_size, image_size),
            Image.Resampling.LANCZOS,
        )

        canvas = Image.new("RGB", (image_size, image_size), fill)

        x = (image_size - image.width) // 2
        y = (image_size - image.height) // 2

        canvas.paste(image, (x, y))
        return canvas

    def _require_model(self):
        if self.model is None:
            raise RuntimeError(
                "No model loaded. Call load_model() or set_model() first."
            )

    @staticmethod
    def _extract_detection_results(result) -> list:
        detections = []
        boxes = getattr(result, "boxes", None)

        if boxes is None:
            return detections

        xyxy = getattr(boxes, "xyxy", [])
        confidences = getattr(boxes, "conf", [])
        class_ids = getattr(boxes, "cls", [])

        def to_list(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            elif hasattr(value, "cpu"):
                value = value.cpu().numpy()

            if hasattr(value, "tolist"):
                return value.tolist()

            return list(value)

        coordinates = to_list(xyxy)
        confidence_values = to_list(confidences)
        class_values = to_list(class_ids)

        names = getattr(result, "names", {})

        for index, box in enumerate(coordinates):
            class_id = int(class_values[index])
            confidence = float(confidence_values[index])

            if isinstance(names, dict):
                label = names.get(class_id, str(class_id))
            elif isinstance(names, (list, tuple)) and class_id < len(names):
                label = names[class_id]
            else:
                label = str(class_id)

            detections.append({
                "class_id": class_id,
                "label": str(label),
                "confidence": confidence,
                "bbox": [float(value) for value in box],
            })

        return detections

    @staticmethod
    def _save_annotated_result(result, output_path: str | Path):
        """Save annotated image."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plotted = result.plot()
        rgb = np.asarray(plotted)[..., ::-1]

        Image.fromarray(rgb).save(output_path)

        return str(output_path)

    def predict_image(
        self,
        image: Any,
        confidence: float = 0.25,
        image_size: int = 640,
        output_path: Optional[str | Path] = None,
    ) -> dict:
        """Run object detection or segmentation on one image."""
        self._require_model()

        if self.task not in self.DETECTION_TASKS:
            raise ValueError(
                "predict_image supports detection, segmentation "
                "and tracking models."
            )

        self._validate_confidence(confidence)
        self._validate_image_size(image_size)

        pil_image = self._open_image(image)
        original_width, original_height = pil_image.size

        results = self.model.predict(
            source=np.asarray(pil_image),
            conf=float(confidence),
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )

        if not results:
            raise RuntimeError("The model returned no prediction results.")

        result = results[0]
        detections = self._extract_detection_results(result)

        annotated_path = None

        if output_path is not None:
            annotated_path = self._save_annotated_result(
                result,
                output_path,
            )

        return {
            "success": True,
            "task": self.task,
            "image_width": original_width,
            "image_height": original_height,
            "detections_count": len(detections),
            "detections": detections,
            "annotated_image_path": annotated_path,
        }

    def predict_classification(
        self,
        image: Any,
        model: Any = None,
        image_size: int = 224,
        class_names: Optional[list] = None,
        top_k: int = 5,
    ) -> dict:
        """Run classification using an already-loaded PyTorch model."""
        model = model or self.model

        if model is None:
            raise RuntimeError("Pass a loaded classification model.")

        self._validate_image_size(image_size)

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        try:
            import torch
        except ImportError as error:
            raise ImportError(
                "PyTorch is required for classification prediction."
            ) from error

        pil_image = self._open_image(image)
        original_width, original_height = pil_image.size

        prepared = self._letterbox_image(pil_image, image_size)

        array = np.asarray(prepared, dtype=np.float32) / 255.0

        tensor = (
            torch.from_numpy(array)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )

        model.to(self.device)
        model.eval()

        with torch.no_grad():
            logits = model(tensor.to(self.device))

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            probabilities = torch.softmax(logits, dim=1)[0]
            count = min(top_k, probabilities.numel())

            scores, indices = torch.topk(probabilities, count)

        names = class_names or self.class_names
        predictions = []

        for score, index in zip(
            scores.cpu().tolist(),
            indices.cpu().tolist(),
        ):
            label = names[index] if index < len(names) else str(index)

            predictions.append({
                "class_id": int(index),
                "label": str(label),
                "confidence": float(score),
            })

        return {
            "success": True,
            "task": "classification",
            "image_width": original_width,
            "image_height": original_height,
            "predicted_class": predictions[0]["label"],
            "confidence": predictions[0]["confidence"],
            "predictions": predictions,
        }

    def predict_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        confidence: float = 0.25,
        image_size: int = 640,
        frame_skip: int = 1,
        max_frames: Optional[int] = None,
    ) -> dict:
        """Run frame-by-frame object detection on a video."""
        self._require_model()

        if self.task not in self.DETECTION_TASKS:
            raise ValueError(
                "Video prediction requires a detection, segmentation "
                "or tracking model."
            )

        self._validate_confidence(confidence)
        self._validate_image_size(image_size)

        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer.")

        if max_frames is not None:
            if not isinstance(max_frames, int) or max_frames <= 0:
                raise ValueError("max_frames must be a positive integer.")

        try:
            import cv2
        except ImportError as error:
            raise ImportError(
                "OpenCV is required. Install using: pip install opencv-python"
            ) from error

        source = Path(video_path)

        if not source.exists() or not source.is_file():
            raise FileNotFoundError(f"Video not found: {source}")

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        capture = cv2.VideoCapture(str(source))

        if not capture.isOpened():
            capture.release()
            raise ValueError("Could not open the input video.")

        writer = None
        processed_frames = 0
        total_detections = 0

        original_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))

        if not fps or not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        frame_index = 0

        try:
            while True:
                success, frame = capture.read()

                if not success:
                    break

                if frame_index % frame_skip != 0:
                    frame_index += 1
                    continue

                results = self.model.predict(
                    source=frame,
                    conf=float(confidence),
                    imgsz=image_size,
                    device=self.device,
                    verbose=False,
                )

                if not results:
                    annotated = frame
                    count = 0
                else:
                    result = results[0]
                    annotated = result.plot()
                    count = len(self._extract_detection_results(result))

                if writer is None:
                    height, width = annotated.shape[:2]
                    codec = cv2.VideoWriter_fourcc(*"mp4v")

                    writer = cv2.VideoWriter(
                        str(destination),
                        codec,
                        fps / frame_skip,
                        (width, height),
                    )

                    if not writer.isOpened():
                        raise RuntimeError("Could not create output video.")

                writer.write(annotated)

                processed_frames += 1
                total_detections += count
                frame_index += 1

                if max_frames is not None and processed_frames >= max_frames:
                    break

        finally:
            capture.release()

            if writer is not None:
                writer.release()

        if processed_frames == 0:
            if destination.exists():
                destination.unlink()

            raise ValueError("No video frames were processed.")

        return {
            "success": True,
            "task": self.task,
            "input_width": original_width,
            "input_height": original_height,
            "fps": fps,
            "frames_processed": processed_frames,
            "total_detections": total_detections,
            "output_path": str(destination),
            "output_exists": destination.exists(),
        }
