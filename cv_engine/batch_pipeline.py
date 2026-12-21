
from pathlib import Path
from typing import Any, Optional

from cv_engine.integration import CVPipeline
from cv_engine.prediction_engine import CVPredictionEngine
from cv_engine.batch_prediction import CVBatchPredictionEngine


class CVBatchPipeline(CVPipeline):
    """
    Batch-enabled CVPipeline.

    Inherits the complete existing CVPipeline workflow and adds:
        - Multiple image prediction
        - Folder prediction
        - Classification model registration
        - Batch reports
        - Batch prediction history and status
    """

    def __init__(
        self,
        work_dir="outputs/cv_pipeline",
        device="cpu",
        image_size=(640, 640),
        batch_size=16,
    ):
        super().__init__(
            work_dir=work_dir,
            device=device,
            image_size=image_size,
        )

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        self.batch_size = batch_size
        self.batch_prediction_dir = self.work_dir / "batch_predictions"
        self.batch_prediction_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.batch_prediction_engine = None
        self.batch_prediction_result = None

    # ---------------------------------------------------------
    # BATCH ENGINE
    # ---------------------------------------------------------

    def _get_batch_prediction_engine(self):
        if not hasattr(self, "prediction_engine"):
            raise RuntimeError(
                "Load a prediction model before batch prediction."
            )

        if self.batch_prediction_engine is None:
            self.batch_prediction_engine = CVBatchPredictionEngine(
                prediction_engine=self.prediction_engine,
                output_dir=self.batch_prediction_dir,
                batch_size=self.batch_size,
            )

        return self.batch_prediction_engine

    def set_batch_size(self, batch_size):
        """Change the number of images grouped in each progress batch."""

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        self.batch_size = batch_size

        # Rebuild the lightweight batch controller.
        self.batch_prediction_engine = None

        return {
            "success": True,
            "batch_size": self.batch_size,
        }

    # ---------------------------------------------------------
    # CLASSIFICATION MODEL
    # ---------------------------------------------------------

    def set_classification_model(
        self,
        model: Any,
        class_names: Optional[list] = None,
    ):
        """
        Register an already-loaded PyTorch classification model.

        The model must return class logits from its forward pass.
        """

        if model is None:
            raise ValueError("A loaded classification model is required.")

        self.prediction_engine = CVPredictionEngine(
            device=self.device,
        )

        result = self.prediction_engine.set_model(
            model=model,
            task="classification",
            class_names=class_names,
        )

        self.batch_prediction_engine = None

        self._record(
            "prediction_model_loading",
            "completed",
            {
                "task": "classification",
                "class_names": result.get("class_names", []),
            },
        )

        return result

    # ---------------------------------------------------------
    # BATCH IMAGE PREDICTION
    # ---------------------------------------------------------

    def predict_batch(
        self,
        images,
        confidence=0.25,
        image_size=None,
        min_confidence=0.0,
        top_k=5,
        save_annotated=True,
        model: Any = None,
        class_names: Optional[list] = None,
    ):
        """
        Predict a collection of images using the loaded model.

        Detection:
            confidence controls the model detection threshold.

        Classification:
            min_confidence flags low-confidence predictions.
        """

        batch_engine = self._get_batch_prediction_engine()

        self.batch_prediction_result = batch_engine.predict_images(
            images=images,
            confidence=confidence,
            image_size=image_size or self.image_size[0],
            min_confidence=min_confidence,
            top_k=top_k,
            save_annotated=save_annotated,
            model=model,
            class_names=class_names,
        )

        summary = self.batch_prediction_result.get("summary", {})

        self.prediction_result = self.batch_prediction_result

        self._record(
            "batch_prediction",
            "completed" if self.batch_prediction_result.get("success") else "failed",
            {
                "prediction_type": "multiple_images",
                **summary,
                "reports": self.batch_prediction_result.get("reports", {}),
            },
        )

        return self.batch_prediction_result

    # ---------------------------------------------------------
    # FOLDER PREDICTION
    # ---------------------------------------------------------

    def predict_folder(
        self,
        folder,
        recursive=True,
        confidence=0.25,
        image_size=None,
        min_confidence=0.0,
        top_k=5,
        save_annotated=True,
        model: Any = None,
        class_names: Optional[list] = None,
    ):
        """Predict all supported images in a folder."""

        batch_engine = self._get_batch_prediction_engine()

        self.batch_prediction_result = batch_engine.predict_folder(
            folder=folder,
            recursive=recursive,
            confidence=confidence,
            image_size=image_size or self.image_size[0],
            min_confidence=min_confidence,
            top_k=top_k,
            save_annotated=save_annotated,
            model=model,
            class_names=class_names,
        )

        summary = self.batch_prediction_result.get("summary", {})

        self.prediction_result = self.batch_prediction_result

        self._record(
            "batch_prediction",
            "completed" if self.batch_prediction_result.get("success") else "failed",
            {
                "prediction_type": "folder",
                "folder": str(folder),
                "recursive": recursive,
                **summary,
                "reports": self.batch_prediction_result.get("reports", {}),
            },
        )

        return self.batch_prediction_result

    # ---------------------------------------------------------
    # BATCH RESULT / STATUS
    # ---------------------------------------------------------

    def get_batch_prediction_result(self):
        """Return the most recent batch prediction result."""
        return self.batch_prediction_result

    def get_status(self):
        status = super().get_status()

        status.update({
            "batch_prediction_available": (
                self.batch_prediction_result is not None
            ),
            "batch_prediction_engine_initialized": (
                self.batch_prediction_engine is not None
            ),
            "batch_size": self.batch_size,
        })

        return status

    # ---------------------------------------------------------
    # RESET
    # ---------------------------------------------------------

    def reset(self, clear_outputs=False):
        result = super().reset(clear_outputs=clear_outputs)

        self.batch_prediction_result = None
        self.batch_prediction_engine = None

        if clear_outputs:
            self.batch_prediction_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        return result
