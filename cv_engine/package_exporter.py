
import json
import re
import shutil
import zipfile
from pathlib import Path
from datetime import datetime, timezone


class CVPackageExporter:
    """Create portable ZIP packages for exported CV models."""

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
            raise ValueError("Model metadata contains invalid JSON.") from error

        if not isinstance(metadata, dict):
            raise ValueError("Model metadata must be a JSON object.")

        return metadata

    @staticmethod
    def _validate_model(export_dir: Path, metadata: dict) -> Path:
        model_file = metadata.get("model_file")

        if not isinstance(model_file, str) or not model_file.strip():
            raise ValueError("Metadata does not contain a valid model_file.")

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

        return model_path

    @staticmethod
    def _requirements_for(metadata: dict) -> list:
        framework = str(metadata.get("framework", "")).lower()
        task = str(metadata.get("task", "")).lower()

        requirements = [
            "numpy",
            "Pillow",
        ]

        if (
            "ultralytics" in framework
            or task in {
                "object_detection",
                "segmentation",
                "object_tracking",
            }
        ):
            requirements.extend([
                "ultralytics",
                "opencv-python",
            ])

        elif "pytorch" in framework or task in {
            "classification",
            "video_classification",
        }:
            requirements.append("torch")

        return sorted(set(requirements))

    @staticmethod
    def _prediction_script(metadata: dict) -> str:
        task = str(metadata.get("task", "")).lower()

        if task in {
            "object_detection",
            "segmentation",
            "object_tracking",
        }:
            return r'''"""
Universal AI Studio - Standalone CV Prediction
Usage:
    python predict.py --input path/to/image.jpg
    python predict.py --input path/to/video.mp4
    python predict.py --input path/to/image.jpg --output results/output.jpg
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Run predictions with the exported CV model."
    )
    parser.add_argument("--input", required=True, help="Image or video path")
    parser.add_argument("--output", default="predictions", help="Output directory")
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

        return r'''"""
Universal AI Studio - Classification package.

The exported checkpoint is provided as an artifact.
Automatic model reconstruction is not available for every custom
classification architecture.

Load the checkpoint using the architecture and preprocessing
configuration used during training.
"""

import json
from pathlib import Path


def main():
    base_dir = Path(__file__).parent
    metadata_path = base_dir / "model" / "model_metadata.json"

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    print("Exported classification model")
    print("Model:", metadata.get("model_name"))
    print("Task:", metadata.get("task"))
    print("Framework:", metadata.get("framework"))
    print("Classes:", metadata.get("class_names"))
    print()
    print(
        "This package contains the trained checkpoint and metadata. "
        "Load it using the original model architecture."
    )


if __name__ == "__main__":
    main()
'''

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
- `predict.py` - Standalone prediction entry point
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

## Run Prediction

For supported Ultralytics detection and segmentation models:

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

## Classification Models

For classification models, this package includes the checkpoint and
metadata. Custom architectures may require their original model
definition and preprocessing pipeline. See `predict.py` for details.

## Dependencies

{requirements_text}

## Important

- CPU is selected by default for the included Ultralytics prediction script.
- Model input size is configurable.
- Source image and video dimensions can vary.
- Processing speed and memory use depend on hardware and input size.
- This package does not include the original training dataset.
"""

    @staticmethod
    def _copy_model(model_path: Path, destination: Path):
        if model_path.is_dir():
            shutil.copytree(model_path, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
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

        # Include metadata alongside the model artifact.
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
                "MODEL_FILE",
                repr(model_path.name),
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
                        arcname=Path(safe_name) / file.relative_to(package_dir),
                    )

        verification = self.verify_package(zip_path)

        if not verification["valid"]:
            raise RuntimeError(
                f"Package verification failed: {verification['errors']}"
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
                    errors.append(f"Corrupted file in ZIP: {bad_file}")

                names = archive.namelist()

                if not names:
                    errors.append("ZIP archive contains no files.")
                else:
                    roots = {
                        Path(name).parts[0]
                        for name in names
                        if Path(name).parts
                    }

                    root = next(iter(roots)) if len(roots) == 1 else None

                    if root is None:
                        errors.append("ZIP package must have one root folder.")
                    else:
                        required_files = [
                            f"{root}/model/model_metadata.json",
                            f"{root}/requirements.txt",
                            f"{root}/package_info.json",
                        ]

                        for required in required_files:
                            if required not in names:
                                errors.append(
                                    f"Required package file missing: {required}"
                                )

                        metadata_name = f"{root}/model/model_metadata.json"

                        if metadata_name in names:
                            try:
                                metadata = json.loads(
                                    archive.read(metadata_name).decode("utf-8")
                                )

                                model_file = metadata.get("model_file")

                                if not isinstance(model_file, str) or not model_file:
                                    errors.append(
                                        "Metadata has no valid model_file."
                                    )
                                else:
                                    model_member = (
                                        f"{root}/model/{model_file}"
                                    )

                                    if model_member not in names:
                                        errors.append(
                                            "Model artifact is missing from ZIP."
                                        )

                            except (json.JSONDecodeError, UnicodeDecodeError):
                                errors.append(
                                    "Model metadata in ZIP is invalid."
                                )

        except zipfile.BadZipFile:
            errors.append("File is not a valid ZIP archive.")
        except OSError as error:
            errors.append(f"Could not read ZIP archive: {error}")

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
