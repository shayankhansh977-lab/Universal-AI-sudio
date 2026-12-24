
"""
Universal AI Studio - Deep Learning Engine

Central exports for TensorFlow and Keras based deep learning modules.
"""

from .dataset_loader import (
    DatasetLoader,
    DatasetLoaderError,
)

from .preprocessing import (
    DataPreprocessor,
    PreprocessingError,
)

from .ann_model import (
    ANNModelBuilder,
    ANNModelError,
    build_ann_model,
)

from .cnn_trainer import (
    CNNModelBuilder,
    CNNModelError,
    build_cnn_model,
)

from .transfer_learning import (
    TransferLearningBuilder,
    TransferLearningError,
    ApplicationPreprocessing,
    build_transfer_model,
)

from .trainer import (
    DeepLearningTrainer,
    ModelTrainer,
    TrainingError,
    TrainingResult,
    train_model,
)

from .model_evaluator import (
    ModelEvaluator,
    DeepLearningModelEvaluator,
    ModelEvaluationError,
    evaluate_model,
)

from .predictor import (
    DeepLearningPredictor,
    ModelPredictor,
    PredictionError,
    predict_tabular,
    predict_images,
)

from .model_exporter import (
    ModelExporter,
    ModelExportError,
)

from .pipeline_manager import (
    DeepLearningPipeline,
    PipelineManager,
    DeepLearningPipelineManager,
    PipelineError,
    run_tabular_pipeline,
    run_image_pipeline,
)


__version__ = "1.0.0"

__all__ = [
    "DatasetLoader",
    "DatasetLoaderError",
    "DataPreprocessor",
    "PreprocessingError",
    "ANNModelBuilder",
    "ANNModelError",
    "build_ann_model",
    "CNNModelBuilder",
    "CNNModelError",
    "build_cnn_model",
    "TransferLearningBuilder",
    "TransferLearningError",
    "ApplicationPreprocessing",
    "build_transfer_model",
    "DeepLearningTrainer",
    "ModelTrainer",
    "TrainingError",
    "TrainingResult",
    "train_model",
    "ModelEvaluator",
    "DeepLearningModelEvaluator",
    "ModelEvaluationError",
    "evaluate_model",
    "DeepLearningPredictor",
    "ModelPredictor",
    "PredictionError",
    "predict_tabular",
    "predict_images",
    "ModelExporter",
    "ModelExportError",
    "DeepLearningPipeline",
    "PipelineManager",
    "DeepLearningPipelineManager",
    "PipelineError",
    "run_tabular_pipeline",
    "run_image_pipeline",
]
