
from pathlib import Path
import json
import time
import copy
import random

import numpy as np


class CVModelTrainer:
    """
    Computer Vision training engine.

    Supported:
    - Image classification: MobileNetV3-Small, ResNet18
    - Object detection: YOLO11n, YOLO11s

    CPU is the default device.
    PyTorch and Ultralytics are imported only when needed.
    """

    CLASSIFICATION_MODELS = {
        "mobilenet_v3_small": "mobilenet_v3_small",
        "resnet18": "resnet18",
    }

    DETECTION_MODELS = {
        "yolo11n": "yolo11n.pt",
        "yolo11n.pt": "yolo11n.pt",
        "yolo11s": "yolo11s.pt",
        "yolo11s.pt": "yolo11s.pt",
    }

    def __init__(self, output_dir="outputs/cv_training", seed=42):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.seed = seed
        self.history = []
        self.training_status = "idle"

    @staticmethod
    def _validate_positive_integer(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    @staticmethod
    def _validate_device(device):
        if not isinstance(device, str) or not device.strip():
            raise ValueError("Device must be a non-empty string.")

        normalized = device.strip().lower()

        if normalized not in ("cpu", "cuda", "mps"):
            raise ValueError("Device must be cpu, cuda, or mps.")

        return normalized

    @staticmethod
    def _validate_task(task):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A valid task is required.")

        task = task.strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "classification": "image_classification",
            "image_classification": "image_classification",
            "detection": "object_detection",
            "object_detection": "object_detection",
        }

        if task not in aliases:
            raise ValueError(
                "Supported training tasks are image_classification "
                "and object_detection."
            )

        return aliases[task]

    @staticmethod
    def _validate_learning_rate(learning_rate):
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or learning_rate <= 0
        ):
            raise ValueError("Learning rate must be greater than zero.")

    @staticmethod
    def _validate_classification_dataset(dataset_path):
        dataset_path = Path(dataset_path)

        if not dataset_path.exists() or not dataset_path.is_dir():
            raise ValueError("Classification dataset directory not found.")

        train_dir = dataset_path / "train"
        val_dir = dataset_path / "val"

        if not train_dir.is_dir():
            raise ValueError(
                "Classification dataset must contain a train/ directory."
            )

        if not val_dir.is_dir():
            raise ValueError(
                "Classification dataset must contain a val/ directory."
            )

        train_classes = sorted(
            folder.name for folder in train_dir.iterdir()
            if folder.is_dir()
        )

        val_classes = sorted(
            folder.name for folder in val_dir.iterdir()
            if folder.is_dir()
        )

        if len(train_classes) < 2:
            raise ValueError(
                "Classification requires at least two training classes."
            )

        if train_classes != val_classes:
            raise ValueError(
                "Train and val directories must contain identical class folders."
            )

        supported = {
            ".jpg", ".jpeg", ".png", ".bmp",
            ".webp", ".tif", ".tiff"
        }

        train_count = sum(
            1 for path in train_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in supported
        )

        val_count = sum(
            1 for path in val_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in supported
        )

        if train_count == 0 or val_count == 0:
            raise ValueError(
                "Both train and val directories must contain images."
            )

        return {
            "train_dir": train_dir,
            "val_dir": val_dir,
            "classes": train_classes,
            "num_classes": len(train_classes),
            "train_images": train_count,
            "val_images": val_count,
        }

    @staticmethod
    def _validate_detection_yaml(data_yaml):
        data_yaml = Path(data_yaml)

        if not data_yaml.exists() or not data_yaml.is_file():
            raise ValueError("YOLO dataset YAML file was not found.")

        if data_yaml.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("Detection dataset must use a YAML file.")

        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required. Install it using: pip install pyyaml"
            ) from exc

        try:
            with data_yaml.open("r", encoding="utf-8") as file:
                config = yaml.safe_load(file)
        except Exception as exc:
            raise ValueError(f"Unable to read dataset YAML: {exc}") from exc

        if not isinstance(config, dict):
            raise ValueError("Invalid YOLO dataset YAML structure.")

        if not config.get("train") or not config.get("val"):
            raise ValueError(
                "YOLO YAML must define both train and val paths."
            )

        if not config.get("names"):
            raise ValueError(
                "YOLO YAML must define class names using 'names'."
            )

        names = config["names"]

        if isinstance(names, list):
            class_count = len(names)
        elif isinstance(names, dict):
            class_count = len(names)
        else:
            raise ValueError("YOLO class names must be a list or dictionary.")

        if class_count < 1:
            raise ValueError("YOLO dataset must contain at least one class.")

        return {
            "yaml_path": data_yaml,
            "config": config,
            "num_classes": class_count,
        }

    @staticmethod
    def _set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)

        try:
            import torch
            torch.manual_seed(seed)

            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    @staticmethod
    def _get_torch_device(device):
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for classification training. "
                "Install a compatible PyTorch version first."
            ) from exc

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but no CUDA-enabled GPU is available."
            )

        if device == "mps" and not (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            raise RuntimeError(
                "MPS was requested but is not available on this system."
            )

        return torch.device(device)

    @staticmethod
    def _build_classification_model(model_name, num_classes, pretrained=True):
        try:
            from torchvision import models
        except ImportError as exc:
            raise ImportError(
                "Torchvision is required. Install a version compatible "
                "with your PyTorch installation."
            ) from exc

        model_name = model_name.lower()

        if model_name == "mobilenet_v3_small":
            weights = (
                models.MobileNet_V3_Small_Weights.DEFAULT
                if pretrained else None
            )
            model = models.mobilenet_v3_small(weights=weights)
            model.classifier[3] = __import__(
                "torch"
            ).nn.Linear(
                model.classifier[3].in_features,
                num_classes
            )

        elif model_name == "resnet18":
            weights = (
                models.ResNet18_Weights.DEFAULT
                if pretrained else None
            )
            model = models.resnet18(weights=weights)
            model.fc = __import__(
                "torch"
            ).nn.Linear(
                model.fc.in_features,
                num_classes
            )

        else:
            raise ValueError(
                f"Unsupported classification model: {model_name}"
            )

        return model

    def train_classification(
        self,
        dataset_path,
        model_name="mobilenet_v3_small",
        epochs=10,
        batch_size=8,
        learning_rate=0.001,
        image_size=224,
        device="cpu",
        pretrained=True,
        resume_from=None,
        num_workers=0,
    ):
        self._validate_positive_integer(epochs, "epochs")
        self._validate_positive_integer(batch_size, "batch_size")
        self._validate_positive_integer(image_size, "image_size")

        if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
            raise ValueError("num_workers must be a non-negative integer.")

        self._validate_learning_rate(learning_rate)

        device = self._validate_device(device)

        model_name = model_name.lower()

        if model_name not in self.CLASSIFICATION_MODELS:
            raise ValueError(
                f"Unsupported classification model: {model_name}"
            )

        dataset = self._validate_classification_dataset(dataset_path)

        self._set_seed(self.seed)

        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader
            from torchvision import datasets, transforms
        except ImportError as exc:
            raise ImportError(
                "PyTorch and Torchvision are required for classification."
            ) from exc

        torch_device = self._get_torch_device(device)

        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        val_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        train_dataset = datasets.ImageFolder(
            str(dataset["train_dir"]),
            transform=train_transform,
        )

        val_dataset = datasets.ImageFolder(
            str(dataset["val_dir"]),
            transform=val_transform,
        )

        if train_dataset.class_to_idx != val_dataset.class_to_idx:
            raise ValueError(
                "Train and validation class mappings do not match."
            )

        pin_memory = device == "cuda"

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        model = self._build_classification_model(
            model_name,
            dataset["num_classes"],
            pretrained=pretrained,
        )

        model = model.to(torch_device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
        )

        criterion = nn.CrossEntropyLoss()

        start_epoch = 0
        best_accuracy = 0.0

        model_dir = self.output_dir / "classification" / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        best_checkpoint = model_dir / "best_model.pth"
        last_checkpoint = model_dir / "last_checkpoint.pth"

        if resume_from is not None:
            resume_path = Path(resume_from)

            if not resume_path.exists():
                raise FileNotFoundError(
                    f"Resume checkpoint not found: {resume_path}"
                )

            checkpoint = torch.load(
                resume_path,
                map_location=torch_device,
                weights_only=False,
            )

            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            start_epoch = checkpoint["epoch"] + 1
            best_accuracy = checkpoint.get("best_accuracy", 0.0)

        self.training_status = "running"
        self.history = []

        started_at = time.time()

        try:
            for epoch in range(start_epoch, epochs):

                model.train()

                train_loss = 0.0
                train_correct = 0
                train_total = 0

                for images, labels in train_loader:

                    images = images.to(torch_device)
                    labels = labels.to(torch_device)

                    optimizer.zero_grad()

                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item() * images.size(0)

                    predictions = outputs.argmax(dim=1)

                    train_correct += (
                        predictions == labels
                    ).sum().item()

                    train_total += labels.size(0)

                average_train_loss = train_loss / max(train_total, 1)
                train_accuracy = train_correct / max(train_total, 1)

                model.eval()

                val_loss = 0.0
                val_correct = 0
                val_total = 0

                with torch.no_grad():

                    for images, labels in val_loader:

                        images = images.to(torch_device)
                        labels = labels.to(torch_device)

                        outputs = model(images)
                        loss = criterion(outputs, labels)

                        val_loss += loss.item() * images.size(0)

                        predictions = outputs.argmax(dim=1)

                        val_correct += (
                            predictions == labels
                        ).sum().item()

                        val_total += labels.size(0)

                average_val_loss = val_loss / max(val_total, 1)
                val_accuracy = val_correct / max(val_total, 1)

                epoch_info = {
                    "epoch": epoch + 1,
                    "train_loss": average_train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": average_val_loss,
                    "val_accuracy": val_accuracy,
                }

                self.history.append(epoch_info)

                checkpoint_data = {
                    "epoch": epoch,
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_accuracy": max(
                        best_accuracy, val_accuracy
                    ),
                    "class_to_idx": train_dataset.class_to_idx,
                    "image_size": image_size,
                }

                torch.save(
                    checkpoint_data,
                    last_checkpoint,
                )

                if val_accuracy >= best_accuracy:
                    best_accuracy = val_accuracy

                    torch.save(
                        checkpoint_data,
                        best_checkpoint,
                    )

            self.training_status = "completed"

        except Exception:
            self.training_status = "failed"
            raise

        elapsed = round(time.time() - started_at, 2)

        result = {
            "task": "image_classification",
            "model_name": model_name,
            "status": self.training_status,
            "epochs_completed": len(self.history) + start_epoch,
            "best_validation_accuracy": best_accuracy,
            "training_history": copy.deepcopy(self.history),
            "best_model_path": str(best_checkpoint),
            "last_checkpoint_path": str(last_checkpoint),
            "class_to_idx": train_dataset.class_to_idx,
            "dataset": {
                "train_images": len(train_dataset),
                "val_images": len(val_dataset),
                "classes": dataset["classes"],
            },
            "device": str(torch_device),
            "elapsed_seconds": elapsed,
        }

        metadata_path = model_dir / "training_results.json"

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        return result

    def train_detection(
        self,
        data_yaml,
        model_name="yolo11n.pt",
        epochs=50,
        batch_size=4,
        image_size=640,
        device="cpu",
        workers=0,
        resume_from=None,
        project_name="cv_detection",
    ):
        self._validate_positive_integer(epochs, "epochs")
        self._validate_positive_integer(batch_size, "batch_size")
        self._validate_positive_integer(image_size, "image_size")

        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ValueError("workers must be a non-negative integer.")

        device = self._validate_device(device)

        model_key = model_name.lower()

        if model_key not in self.DETECTION_MODELS:
            raise ValueError(
                f"Unsupported detection model: {model_name}"
            )

        dataset = self._validate_detection_yaml(data_yaml)

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for object detection. "
                "Install it using: pip install ultralytics"
            ) from exc

        if resume_from is not None:
            resume_path = Path(resume_from)

            if not resume_path.exists():
                raise FileNotFoundError(
                    f"Resume checkpoint not found: {resume_path}"
                )

            model = YOLO(str(resume_path))
            resume = True

        else:
            model = YOLO(self.DETECTION_MODELS[model_key])
            resume = False

        model_dir = self.output_dir / "detection" / project_name
        model_dir.mkdir(parents=True, exist_ok=True)

        self.training_status = "running"
        started_at = time.time()

        try:
            results = model.train(
                data=str(dataset["yaml_path"].resolve()),
                epochs=epochs,
                batch=batch_size,
                imgsz=image_size,
                device=device,
                workers=workers,
                project=str(model_dir.resolve()),
                name="training",
                exist_ok=True,
                resume=resume,
                save=True,
                save_period=1,
                plots=True,
                verbose=True,
            )

            self.training_status = "completed"

        except Exception:
            self.training_status = "failed"
            raise

        save_dir = Path(
            getattr(results, "save_dir", model_dir / "training")
        )

        weights_dir = save_dir / "weights"

        best_model = weights_dir / "best.pt"
        last_model = weights_dir / "last.pt"

        elapsed = round(time.time() - started_at, 2)

        result = {
            "task": "object_detection",
            "model_name": self.DETECTION_MODELS[model_key],
            "status": self.training_status,
            "best_model_path": (
                str(best_model) if best_model.exists() else None
            ),
            "last_checkpoint_path": (
                str(last_model) if last_model.exists() else None
            ),
            "save_directory": str(save_dir),
            "num_classes": dataset["num_classes"],
            "device": device,
            "elapsed_seconds": elapsed,
            "training_results": str(results),
        }

        metadata_path = save_dir / "training_results.json"

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        return result

    def train(
        self,
        task,
        dataset_path,
        model_name=None,
        **kwargs,
    ):
        """
        Main training entry point.
        """

        normalized_task = self._validate_task(task)

        if normalized_task == "image_classification":
            return self.train_classification(
                dataset_path=dataset_path,
                model_name=model_name or "mobilenet_v3_small",
                **kwargs,
            )

        if normalized_task == "object_detection":
            return self.train_detection(
                data_yaml=dataset_path,
                model_name=model_name or "yolo11n.pt",
                **kwargs,
            )

        raise ValueError("Unsupported training task.")
