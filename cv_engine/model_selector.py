
from copy import deepcopy
import os
import platform


class CVModelSelector:
    """
    Computer Vision model recommendation engine.

    Recommends models based on:
    - Computer Vision task
    - Dataset size
    - Number of classes
    - Available CPU cores and RAM
    - Speed and resource requirements

    This module recommends models only.
    It does not download models or start training.
    """

    MODEL_REGISTRY = {
        "image_classification": [
            {
                "name": "MobileNetV3-Small",
                "model_id": "mobilenet_v3_small",
                "framework": "PyTorch / Torchvision",
                "speed": "Very Fast",
                "resource_level": "Low",
                "recommended": True,
                "description": "Lightweight image classification model for CPU systems.",
                "pretrained": True,
            },
            {
                "name": "ResNet18",
                "model_id": "resnet18",
                "framework": "PyTorch / Torchvision",
                "speed": "Fast",
                "resource_level": "Low",
                "recommended": False,
                "description": "Reliable baseline model for image classification.",
                "pretrained": True,
            },
            {
                "name": "EfficientNet-B0",
                "model_id": "efficientnet_b0",
                "framework": "PyTorch / Torchvision",
                "speed": "Moderate",
                "resource_level": "Medium",
                "recommended": False,
                "description": "Efficient architecture with a good accuracy and compute balance.",
                "pretrained": True,
            },
        ],

        "object_detection": [
            {
                "name": "YOLO11n",
                "model_id": "yolo11n.pt",
                "framework": "Ultralytics",
                "speed": "Very Fast",
                "resource_level": "Low",
                "recommended": True,
                "description": "Nano object detector suitable for CPU inference and lightweight training experiments.",
                "pretrained": True,
            },
            {
                "name": "YOLO11s",
                "model_id": "yolo11s.pt",
                "framework": "Ultralytics",
                "speed": "Fast",
                "resource_level": "Medium",
                "recommended": False,
                "description": "Small detector offering a larger model capacity.",
                "pretrained": True,
            },
        ],

        "image_segmentation": [
            {
                "name": "YOLO11n-Seg",
                "model_id": "yolo11n-seg.pt",
                "framework": "Ultralytics",
                "speed": "Fast",
                "resource_level": "Low",
                "recommended": True,
                "description": "Lightweight instance segmentation model.",
                "pretrained": True,
            },
            {
                "name": "YOLO11s-Seg",
                "model_id": "yolo11s-seg.pt",
                "framework": "Ultralytics",
                "speed": "Moderate",
                "resource_level": "Medium",
                "recommended": False,
                "description": "Small instance segmentation model with greater capacity.",
                "pretrained": True,
            },
        ],

        "video_classification": [
            {
                "name": "R3D-18",
                "model_id": "r3d_18",
                "framework": "PyTorch / Torchvision",
                "speed": "Moderate",
                "resource_level": "High",
                "recommended": True,
                "description": "3D CNN baseline for video classification using sampled video clips.",
                "pretrained": True,
            },
        ],
    }

    TASK_ALIASES = {
        "classification": "image_classification",
        "image classification": "image_classification",
        "image_classification": "image_classification",
        "image-classification": "image_classification",

        "detection": "object_detection",
        "object detection": "object_detection",
        "object_detection": "object_detection",
        "object-detection": "object_detection",

        "segmentation": "image_segmentation",
        "image segmentation": "image_segmentation",
        "image_segmentation": "image_segmentation",
        "image-segmentation": "image_segmentation",

        "video classification": "video_classification",
        "video_classification": "video_classification",
        "video-classification": "video_classification",
    }

    def __init__(self):
        self.hardware_info = self.detect_hardware()

    @staticmethod
    def normalize_task(task):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A valid task name is required.")

        normalized = task.strip().lower()

        if normalized not in CVModelSelector.TASK_ALIASES:
            supported = ", ".join(
                CVModelSelector.get_supported_tasks()
            )
            raise ValueError(
                f"Unsupported task '{task}'. Supported tasks: {supported}"
            )

        return CVModelSelector.TASK_ALIASES[normalized]

    @staticmethod
    def get_supported_tasks():
        return list(CVModelSelector.MODEL_REGISTRY.keys())

    @staticmethod
    def get_models_for_task(task):
        normalized_task = CVModelSelector.normalize_task(task)

        return deepcopy(
            CVModelSelector.MODEL_REGISTRY[normalized_task]
        )

    @staticmethod
    def get_model_info(model_id):
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("A valid model ID is required.")

        for models in CVModelSelector.MODEL_REGISTRY.values():
            for model in models:
                if model["model_id"].lower() == model_id.strip().lower():
                    return deepcopy(model)

        return None

    @staticmethod
    def detect_hardware():
        """
        Detect basic system resources.

        GPU detection is intentionally not assumed.
        The training module will perform actual framework/device checks.
        """

        cpu_cores = os.cpu_count() or 1

        try:
            import psutil
            ram_gb = round(
                psutil.virtual_memory().total / (1024 ** 3), 2
            )
        except ImportError:
            ram_gb = None

        return {
            "cpu_cores": cpu_cores,
            "ram_gb": ram_gb,
            "system": platform.system(),
            "machine": platform.machine(),
            "device": "cpu",
            "gpu_detected": False,
        }

    @staticmethod
    def _get_number(dataset_info, keys, default=0):
        if not isinstance(dataset_info, dict):
            return default

        for key in keys:
            value = dataset_info.get(key)

            if isinstance(value, (int, float)) and value >= 0:
                return value

        return default

    @staticmethod
    def _get_class_count(dataset_info):
        if not isinstance(dataset_info, dict):
            return 0

        classes = dataset_info.get("classes")

        if isinstance(classes, (list, tuple, set)):
            return len(classes)

        if isinstance(classes, dict):
            return len(classes)

        return CVModelSelector._get_number(
            dataset_info,
            ["num_classes", "class_count", "total_classes"],
            default=0,
        )

    @staticmethod
    def _resource_level(ram_gb):
        if ram_gb is None:
            return "unknown"

        if ram_gb < 4:
            return "very_low"

        if ram_gb < 8:
            return "low"

        if ram_gb < 16:
            return "medium"

        return "high"

    def select_model(
        self,
        task,
        dataset_info=None,
        hardware_info=None,
        prefer_speed=True,
    ):
        """
        Select the most suitable model for a task.

        dataset_info example:
            {
                "total_images": 1000,
                "num_classes": 5,
                "classes": ["cat", "dog"],
                "total_size_mb": 250
            }

        hardware_info example:
            {
                "cpu_cores": 4,
                "ram_gb": 8,
                "device": "cpu"
            }
        """

        normalized_task = self.normalize_task(task)

        if dataset_info is None:
            dataset_info = {}

        if not isinstance(dataset_info, dict):
            raise ValueError("dataset_info must be a dictionary.")

        if hardware_info is None:
            hardware_info = self.hardware_info

        if not isinstance(hardware_info, dict):
            raise ValueError("hardware_info must be a dictionary.")

        total_images = self._get_number(
            dataset_info,
            ["total_images", "image_count", "total_files", "num_images"],
        )

        total_size_mb = self._get_number(
            dataset_info,
            ["total_size_mb", "dataset_size_mb", "size_mb"],
        )

        class_count = self._get_class_count(dataset_info)

        ram_gb = hardware_info.get("ram_gb")
        cpu_cores = hardware_info.get("cpu_cores", 1)

        models = self.get_models_for_task(normalized_task)

        recommendations = []

        for model in models:
            score = 100

            if model["resource_level"] == "Medium":
                if ram_gb is not None and ram_gb < 8:
                    score -= 25

            elif model["resource_level"] == "High":
                if ram_gb is not None and ram_gb < 16:
                    score -= 35

            if prefer_speed:
                if model["speed"] == "Very Fast":
                    score += 15
                elif model["speed"] == "Fast":
                    score += 10

            if cpu_cores <= 2 and model["resource_level"] != "Low":
                score -= 15

            if total_images > 50000 and model["resource_level"] == "Low":
                score += 5

            model_result = deepcopy(model)
            model_result["suitability_score"] = max(
                0, min(100, score)
            )

            recommendations.append(model_result)

        recommendations.sort(
            key=lambda item: item["suitability_score"],
            reverse=True,
        )

        best_model = recommendations[0]

        warnings = []

        if ram_gb is not None and ram_gb < 4:
            warnings.append(
                "System RAM is below 4 GB. Training may be very slow "
                "or may fail for larger datasets."
            )

        if total_size_mb > 5000:
            warnings.append(
                "Dataset is larger than 5 GB. Use batch processing "
                "and monitor available storage and RAM."
            )

        if total_images == 0:
            warnings.append(
                "Dataset image count was not provided. "
                "Recommendation is based mainly on task and hardware."
            )

        if class_count == 0 and normalized_task in (
            "image_classification",
            "video_classification",
        ):
            warnings.append(
                "Class count was not provided. Confirm class labels "
                "before starting classification training."
            )

        if normalized_task == "video_classification":
            warnings.append(
                "Video classification requires sampled clips and "
                "a video-specific dataset preparation pipeline."
            )

        if normalized_task == "image_segmentation":
            warnings.append(
                "Segmentation training requires suitable mask or "
                "polygon annotations."
            )

        if normalized_task == "object_detection":
            warnings.append(
                "Custom object detection training requires valid "
                "bounding-box annotations."
            )

        return {
            "task": normalized_task,
            "best_model": best_model,
            "recommendations": recommendations,
            "dataset_summary": {
                "total_images": total_images,
                "total_size_mb": total_size_mb,
                "class_count": class_count,
            },
            "hardware": deepcopy(hardware_info),
            "resource_level": self._resource_level(ram_gb),
            "warnings": warnings,
            "selection_reason": (
                f"{best_model['name']} is recommended for "
                f"{normalized_task.replace('_', ' ')} "
                f"based on its speed and resource requirements."
            ),
        }

    def recommend_model(
        self,
        task,
        dataset_info=None,
        hardware_info=None,
        prefer_speed=True,
    ):
        """Alias for select_model."""

        return self.select_model(
            task=task,
            dataset_info=dataset_info,
            hardware_info=hardware_info,
            prefer_speed=prefer_speed,
        )
