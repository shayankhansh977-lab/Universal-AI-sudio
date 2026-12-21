
import json
import re
import shutil
import zipfile
from pathlib import Path
from datetime import datetime, timezone


class CVPackageExporter:
    """Create portable ZIP packages for exported CV models."""

    DETECTION_TASKS = {
        "object_detection",
        "segmentation",
        "object_tracking",
    }

    CLASSIFICATION_TASKS = {
        "classification",
        "image_classification",
    }

    SUPPORTED_TORCH_ARCHITECTURES = {
        "mobilenet_v3_small",
        "resnet18",
    }

    def __init__(self, output_dir="outputs/cv_packages"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Package name cannot be empty.")

        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip())
        safe = safe.strip("._-")

        if not safe:
            raise ValueError("Package name is invalid.")

        return safe[:100]

    @staticmethod
    def _load_metadata(export_dir: Path) -> dict:
        metadata_path = export_dir / "model_metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(
                "model_metadata.json not found in model export directory."
            )

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(
                "Model metadata contains invalid JSON."
            ) from error

        if not isinstance(metadata, dict):
            raise ValueError("Model metadata must be a JSON object.")

        return metadata

    @staticmethod
    def _validate_model(export_dir: Path, metadata: dict) -> Path:
        model_file = metadata.get("model_file")

        if not isinstance(model_file, str) or not model_file.strip():
            raise ValueError(
                "Metadata does not contain a valid model_file."
            )

        model_path = (export_dir / model_file).resolve()

        try:
            model_path.relative_to(export_dir.resolve())
        except ValueError as error:
            raise ValueError(
                "Model path points outside the export directory."
            ) from error

        if not model_path.exists():
            raise FileNotFoundError("Model artifact does not exist.")

        if model_path.is_file() and model_path.stat().st_size == 0:
            raise ValueError("Model artifact is empty.")

        if model_path.is_dir() and not any(model_path.iterdir()):
            raise ValueError("Model artifact directory is empty.")

        return model_path

    @staticmethod
    def _normalize_task(task: str) -> str:
        task = str(task or "").strip().lower()

        aliases = {
            "image_classification": "classification",
            "object-detection": "object_detection",
            "object-tracking": "object_tracking",
        }

        return aliases.get(task, task)

    @classmethod
    def _requirements_for(cls, metadata: dict) -> list:
        framework = str(metadata.get("framework", "")).lower()
        task = cls._normalize_task(metadata.get("task", ""))

        requirements = ["numpy", "Pillow"]

        if (
            "ultralytics" in framework
            or task in cls.DETECTION_TASKS
        ):
            requirements.extend([
                "ultralytics",
                "opencv-python",
            ])

        elif "pytorch" in framework:
            requirements.extend([
                "torch",
                "torchvision",
            ])

        elif "tensorflow" in framework:
            requirements.append("tensorflow")

        return sorted(set(requirements))

    @staticmethod
    def _detection_prediction_script() -> str:
        return r'''"""
Universal AI Studio - Standalone Detection Prediction

Usage:
    python predict.py --input image.jpg
    python predict.py --input video.mp4
    python predict.py --input image.jpg --confidence 0.4
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

MODEL_FILE = __MODEL_FILE__


def main():
    parser = argparse.ArgumentParser(
        description="Run predictions with the exported CV model."
    )

    parser.add_argument("--input", required=True, help="Image or video path")
    parser.add_argument("--output", default="predictions")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if not 0 <= args.confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if args.image_size <= 0:
        raise ValueError("Image size must be positive.")

    source = Path(args.input)

    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(__file__).parent / "model" / MODEL_FILE

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(source),
        conf=args.confidence,
        imgsz=args.image_size,
        device=args.device,
        project=str(output_dir),
        name="results",
        exist_ok=True,
        save=True,
        verbose=False,
    )

    print(f"Processed input: {source}")
    print(f"Results saved in: {output_dir / 'results'}")
    print(f"Prediction results: {len(results)}")


if __name__ == "__main__":
    main()
'''

    @staticmethod
    def _pytorch_classification_script() -> str:
        return r'''"""
Universal AI Studio - Standalone PyTorch Classification

Supported architectures:
    - mobilenet_v3_small
    - resnet18

Usage:
    python predict.py --input image.jpg
    python predict.py --input image.jpg --top-k 2
    python predict.py --input image.jpg --device cpu
    python predict.py --input image.jpg --output predictions.json
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision import transforms


MODEL_FILE = __MODEL_FILE__


def load_checkpoint(checkpoint_path, device):
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

    if not isinstance(checkpoint, dict):
        raise ValueError("Unsupported checkpoint format.")

    state_dict = checkpoint.get("model_state_dict")

    if state_dict is None:
        raise ValueError(
            "Checkpoint does not contain model_state_dict."
        )

    return checkpoint, state_dict


def build_model(architecture, num_classes):
    if architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        input_features = model.classifier[-1].in_features

        model.classifier[-1] = nn.Linear(
            input_features,
            num_classes,
        )

    elif architecture == "resnet18":
        model = models.resnet18(weights=None)
        input_features = model.fc.in_features

        model.fc = nn.Linear(
            input_features,
            num_classes,
        )

    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            "Supported: mobilenet_v3_small, resnet18."
        )

    return model


def get_class_names(checkpoint, metadata):
    class_to_idx = checkpoint.get("class_to_idx")

    if isinstance(class_to_idx, dict) and class_to_idx:
        return [
            name
            for name, index in sorted(
                class_to_idx.items(),
                key=lambda item: item[1],
            )
        ]

    class_names = metadata.get("class_names")

    if isinstance(class_names, list) and class_names:
        return [str(name) for name in class_names]

    raise ValueError(
        "Class names are missing from checkpoint and metadata."
    )


def load_model(base_dir, device):
    model_path = base_dir / "model" / MODEL_FILE
    metadata_path = base_dir / "model" / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    checkpoint, state_dict = load_checkpoint(
        model_path,
        device,
    )

    model_config = metadata.get("model_config") or {}

    architecture = (
        model_config.get("architecture")
        or model_config.get("model_name")
        or checkpoint.get("model_name")
        or metadata.get("model_name")
    )

    if not architecture:
        raise ValueError(
            "Model architecture is missing from metadata/checkpoint."
        )

    class_names = get_class_names(checkpoint, metadata)

    model = build_model(
        architecture,
        len(class_names),
    )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    image_size = (
        model_config.get("image_size")
        or checkpoint.get("image_size")
        or 224
    )

    if isinstance(image_size, (list, tuple)):
        image_size = max(image_size)

    image_size = int(image_size)

    if image_size <= 0:
        raise ValueError("Invalid image size in model configuration.")

    return model, class_names, image_size, metadata


def preprocess_image(image_path, image_size):
    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:
        raise ValueError("Invalid image dimensions.")

    scale = min(
        image_size / original_width,
        image_size / original_height,
    )

    new_width = max(1, round(original_width * scale))
    new_height = max(1, round(original_height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (image_size, image_size),
        (0, 0, 0),
    )

    left = (image_size - new_width) // 2
    top = (image_size - new_height) // 2

    canvas.paste(image, (left, top))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    tensor = transform(canvas).unsqueeze(0)

    return tensor, (original_width, original_height)


def predict(model, image_tensor, class_names, device, top_k):
    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    count = min(top_k, len(class_names))

    scores, indices = torch.topk(
        probabilities,
        k=count,
    )

    predictions = []

    for score, index in zip(
        scores.cpu().tolist(),
        indices.cpu().tolist(),
    ):
        predictions.append({
            "class": class_names[index],
            "confidence": float(score),
        })

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Standalone PyTorch image classification."
    )

    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output", default="prediction.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError("top-k must be greater than zero.")

    image_path = Path(args.input)

    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )

    device = torch.device(args.device)
    base_dir = Path(__file__).parent

    model, class_names, image_size, metadata = load_model(
        base_dir,
        device,
    )

    image_tensor, original_size = preprocess_image(
        image_path,
        image_size,
    )

    predictions = predict(
        model,
        image_tensor,
        class_names,
        device,
        args.top_k,
    )

    result = {
        "success": True,
        "task": "classification",
        "model_name": metadata.get("model_name"),
        "framework": "pytorch",
        "input_image": str(image_path),
        "image_width": original_size[0],
        "image_height": original_size[1],
        "predicted_class": predictions[0]["class"],
        "confidence": predictions[0]["confidence"],
        "predictions": predictions,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("\nClassification Result")
    print("---------------------")
    print("Predicted class:", result["predicted_class"])
    print("Confidence:", f"{result['confidence']:.4f}")

    print("\nTop predictions:")

    for item in predictions:
        print(
            f"- {item['class']}: {item['confidence']:.4f}"
        )

    print(f"\nJSON result saved: {output_path}")


if __name__ == "__main__":
    main()
'''

    @staticmethod
    def _metadata_prediction_script() -> str:
        return r'''"""
Universal AI Studio - Classification and Model Package Information

This package contains a model artifact and its metadata.
Automatic inference is not implemented for every model type.
"""

import json
from pathlib import Path


def main():
    base_dir = Path(__file__).parent
    metadata_path = base_dir / "model" / "model_metadata.json"

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    print("Exported CV Model")
    print("-----------------")
    print("Model:", metadata.get("model_name"))
    print("Task:", metadata.get("task"))
    print("Framework:", metadata.get("framework"))
    print("Classes:", metadata.get("class_names"))
    print()
    print(
        "The model artifact and metadata are included in this package. "
        "Automatic prediction is not available for this model type yet."
    )


if __name__ == "__main__":
    main()
'''

    @classmethod
    def _prediction_script(cls, metadata: dict) -> str:
        task = cls._normalize_task(metadata.get("task", ""))
        framework = str(
            metadata.get("framework", "")
        ).strip().lower()

        if task in cls.DETECTION_TASKS:
            return cls._detection_prediction_script()

        if (
            task == "classification"
            and "pytorch" in framework
        ):
            return cls._pytorch_classification_script()

        if task in cls.CLASSIFICATION_TASKS:
            # Keeps compatibility with metadata that has no framework.
            return cls._metadata_prediction_script()

        return cls._metadata_prediction_script()

    @staticmethod
    def _readme(metadata: dict, requirements: list) -> str:
        model_name = metadata.get("model_name", "CV Model")
        task = metadata.get("task", "unknown")
        framework = metadata.get("framework", "unknown")
        version = metadata.get("version", "1.0.0")

        requirements_text = "\n".join(
            f"- {item}" for item in requirements
        )

        return f"""# {model_name}

Exported using Universal AI Studio.

## Model Information

- Model: {model_name}
- Task: {task}
- Framework: {framework}
- Version: {version}

## Package Contents

- `model/` - Trained model artifact and metadata
- `predict.py` - Prediction entry point
- `requirements.txt` - Python dependencies
- `README.md` - Package instructions

## Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\\Scripts\\Activate.ps1
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## PyTorch Classification

For supported PyTorch classification models:

```bash
python predict.py --input path/to/image.jpg
```

Choose the number of predictions:

```bash
python predict.py --input path/to/image.jpg --top-k 3
```

Save output JSON:

```bash
python predict.py --input path/to/image.jpg --output results/prediction.json
```

Use GPU when available:

```bash
python predict.py --input path/to/image.jpg --device cuda
```

Supported packaged classification architectures:
- MobileNetV3 Small
- ResNet18

## Object Detection and Segmentation

For supported Ultralytics models:

```bash
python predict.py --input path/to/image.jpg
```

For video:

```bash
python predict.py --input path/to/video.mp4
```

Choose a custom output directory:

```bash
python predict.py --input path/to/image.jpg --output results
```

Set confidence and model input size:

```bash
python predict.py --input path/to/image.jpg --confidence 0.4 --image-size 640
```

## Dependencies

{requirements_text}

## Important

- CPU is selected by default.
- CUDA can be selected for supported PyTorch inference.
- Classification preprocessing uses aspect-ratio-preserving padding.
- Input image dimensions can vary.
- Processing speed and memory use depend on hardware and input size.
- This package does not include the original training dataset.
- Custom classification architectures may require additional model definitions.
"""

    @staticmethod
    def _copy_model(model_path: Path, destination: Path):
        destination.parent.mkdir(parents=True, exist_ok=True)

        if model_path.is_dir():
            shutil.copytree(model_path, destination)
        else:
            shutil.copy2(model_path, destination)

    def create_package(
        self,
        export_dir: str | Path,
        package_name: str | None = None,
        include_readme: bool = True,
        include_prediction_script: bool = True,
    ) -> dict:
        """Build a portable ZIP package from a model export directory."""

        export_dir = Path(export_dir).expanduser()

        if not export_dir.exists() or not export_dir.is_dir():
            raise FileNotFoundError(
                f"Model export directory not found: {export_dir}"
            )

        metadata = self._load_metadata(export_dir)
        model_path = self._validate_model(export_dir, metadata)

        default_name = metadata.get("model_name", export_dir.name)
        safe_name = self._safe_name(package_name or default_name)

        package_dir = self.output_dir / safe_name
        zip_path = self.output_dir / f"{safe_name}.zip"

        if package_dir.exists():
            shutil.rmtree(package_dir)

        if zip_path.exists():
            zip_path.unlink()

        package_dir.mkdir(parents=True, exist_ok=True)

        model_dir = package_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        self._copy_model(
            model_path,
            model_dir / model_path.name,
        )

        shutil.copy2(
            export_dir / "model_metadata.json",
            model_dir / "model_metadata.json",
        )

        requirements = self._requirements_for(metadata)

        requirements_path = package_dir / "requirements.txt"
        requirements_path.write_text(
            "\n".join(requirements) + "\n",
            encoding="utf-8",
        )

        if include_prediction_script:
            script = self._prediction_script(metadata)

            script = script.replace(
                "__MODEL_FILE__",
                json.dumps(model_path.name),
            )

            (package_dir / "predict.py").write_text(
                script,
                encoding="utf-8",
            )

        if include_readme:
            (package_dir / "README.md").write_text(
                self._readme(metadata, requirements),
                encoding="utf-8",
            )

        package_info = {
            "package_name": safe_name,
            "model_name": metadata.get("model_name"),
            "task": metadata.get("task"),
            "framework": metadata.get("framework"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": sorted(
                file.relative_to(package_dir).as_posix()
                for file in package_dir.rglob("*")
                if file.is_file()
            ),
        }

        (package_dir / "package_info.json").write_text(
            json.dumps(package_info, indent=4),
            encoding="utf-8",
        )

        with zipfile.ZipFile(
            zip_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            for file in sorted(package_dir.rglob("*")):
                if file.is_file():
                    archive.write(
                        file,
                        arcname=(
                            Path(safe_name)
                            / file.relative_to(package_dir)
                        ),
                    )

        verification = self.verify_package(zip_path)

        if not verification["valid"]:
            raise RuntimeError(
                "Package verification failed: "
                f"{verification['errors']}"
            )

        return {
            "success": True,
            "package_name": safe_name,
            "package_dir": str(package_dir),
            "zip_path": str(zip_path),
            "zip_size_bytes": zip_path.stat().st_size,
            "files_count": len(package_info["files"]),
            "task": metadata.get("task"),
            "verification": verification,
        }

    def verify_package(self, zip_path: str | Path) -> dict:
        """Verify ZIP integrity and required package files."""

        zip_path = Path(zip_path)

        if not zip_path.exists() or not zip_path.is_file():
            return {
                "valid": False,
                "errors": ["ZIP package does not exist."],
            }

        if zip_path.stat().st_size == 0:
            return {
                "valid": False,
                "errors": ["ZIP package is empty."],
            }

        errors = []

        try:
            with zipfile.ZipFile(zip_path, "r") as archive:
                bad_file = archive.testzip()

                if bad_file:
                    errors.append(
                        f"Corrupted file in ZIP: {bad_file}"
                    )

                names = archive.namelist()
                name_set = set(names)

                if not names:
                    errors.append("ZIP archive contains no files.")
                else:
                    roots = {
                        Path(name).parts[0]
                        for name in names
                        if Path(name).parts
                    }

                    root = (
                        next(iter(roots))
                        if len(roots) == 1
                        else None
                    )

                    if root is None:
                        errors.append(
                            "ZIP package must have one root folder."
                        )
                    else:
                        required_files = [
                            f"{root}/model/model_metadata.json",
                            f"{root}/requirements.txt",
                            f"{root}/package_info.json",
                        ]

                        for required in required_files:
                            if required not in name_set:
                                errors.append(
                                    "Required package file missing: "
                                    f"{required}"
                                )

                        metadata_name = (
                            f"{root}/model/model_metadata.json"
                        )

                        if metadata_name in name_set:
                            try:
                                metadata = json.loads(
                                    archive.read(metadata_name).decode("utf-8")
                                )

                                model_file = metadata.get("model_file")

                                if (
                                    not isinstance(model_file, str)
                                    or not model_file.strip()
                                ):
                                    errors.append(
                                        "Metadata has no valid model_file."
                                    )
                                else:
                                    model_member = (
                                        f"{root}/model/{model_file}"
                                    )

                                    model_exists = (
                                        model_member in name_set
                                        or any(
                                            name.startswith(
                                                model_member.rstrip("/") + "/"
                                            )
                                            for name in names
                                        )
                                    )

                                    if not model_exists:
                                        errors.append(
                                            "Model artifact is missing from ZIP."
                                        )

                            except (
                                json.JSONDecodeError,
                                UnicodeDecodeError,
                            ):
                                errors.append(
                                    "Model metadata in ZIP is invalid."
                                )

        except zipfile.BadZipFile:
            errors.append("File is not a valid ZIP archive.")

        except OSError as error:
            errors.append(
                f"Could not read ZIP archive: {error}"
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "zip_path": str(zip_path),
        }

    def get_package_summary(self) -> dict:
        """List generated ZIP packages."""

        packages = []

        for path in sorted(self.output_dir.glob("*.zip")):
            verification = self.verify_package(path)

            packages.append({
                "name": path.stem,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "valid": verification["valid"],
                "errors": verification["errors"],
            })

        return {
            "total_packages": len(packages),
            "valid_packages": sum(
                item["valid"] for item in packages
            ),
            "invalid_packages": sum(
                not item["valid"] for item in packages
            ),
            "packages": packages,
        }
