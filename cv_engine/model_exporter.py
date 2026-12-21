import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class CVModelExporter:
    """Export, document, and verify trained Computer Vision models."""

    SUPPORTED_TASKS = {
        "classification",
        "object_detection",
        "segmentation",
        "video_classification",
        "object_tracking",
    }

    def __init__(self, output_dir="outputs/cv_exports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Model name cannot be empty.")

        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip())
        safe = safe.strip("._-")

        if not safe:
            raise ValueError("Model name is invalid.")

        return safe[:100]

    @staticmethod
    def _normalize_task(task: str) -> str:
        aliases = {
            "image_classification": "classification",
            "detection": "object_detection",
            "object-detection": "object_detection",
            "image_segmentation": "segmentation",
            "video-classification": "video_classification",
            "tracking": "object_tracking",
        }

        normalized = str(task).strip().lower()
        normalized = aliases.get(normalized, normalized)

        if normalized not in CVModelExporter.SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task: {task}")

        return normalized

    @staticmethod
    def _json_safe(value: Any):
        """Convert common Python and NumPy values into JSON-safe values."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, dict):
            return {
                str(key): CVModelExporter._json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            return [CVModelExporter._json_safe(item) for item in value]

        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, TypeError):
                pass

        if hasattr(value, "tolist"):
            try:
                return value.tolist()
            except (ValueError, TypeError):
                pass

        return str(value)

    @staticmethod
    def calculate_checksum(path: str | Path) -> str:
        """Calculate SHA256 for a file or directory."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        digest = hashlib.sha256()

        if path.is_file():
            with path.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()

        for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
            relative_path = file_path.relative_to(path).as_posix()
            digest.update(relative_path.encode("utf-8"))

            with file_path.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)

        return digest.hexdigest()

    def export_model(
        self,
        model_path: str | Path,
        model_name: str,
        task: str,
        framework: str = "pytorch",
        metrics: Optional[dict] = None,
        model_config: Optional[dict] = None,
        class_names: Optional[list] = None,
        description: str = "",
        version: str = "1.0.0",
        include_checksum: bool = True,
    ) -> dict:
        """
        Copy a trained model into its own export directory
        and generate model_metadata.json.
        """
        source = Path(model_path).expanduser()

        if not source.exists():
            raise FileNotFoundError(f"Model not found: {source}")

        if not source.is_file() and not source.is_dir():
            raise ValueError("Model path must be a file or directory.")

        safe_name = self._safe_name(model_name)
        normalized_task = self._normalize_task(task)

        if not isinstance(framework, str) or not framework.strip():
            raise ValueError("Framework cannot be empty.")

        if metrics is not None and not isinstance(metrics, dict):
            raise ValueError("Metrics must be a dictionary.")

        if model_config is not None and not isinstance(model_config, dict):
            raise ValueError("Model config must be a dictionary.")

        if class_names is not None and not isinstance(class_names, (list, tuple)):
            raise ValueError("Class names must be a list or tuple.")

        export_dir = self.output_dir / safe_name
        export_dir.mkdir(parents=True, exist_ok=True)

        destination = export_dir / source.name

        # Avoid copying a file onto itself.
        if source.resolve() != destination.resolve():
            if source.is_dir():
                if destination.exists():
                    shutil.rmtree(destination)

                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)

        model_checksum = (
            self.calculate_checksum(destination)
            if include_checksum
            else None
        )

        metadata = {
            "model_name": safe_name,
            "version": str(version),
            "task": normalized_task,
            "framework": framework.strip().lower(),
            "model_file": destination.name,
            "model_type": "directory" if destination.is_dir() else "file",
            "description": str(description),
            "class_names": self._json_safe(list(class_names or [])),
            "metrics": self._json_safe(metrics or {}),
            "model_config": self._json_safe(model_config or {}),
            "model_size_bytes": self._get_size(destination),
            "sha256": model_checksum,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

        metadata_path = export_dir / "model_metadata.json"

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4, ensure_ascii=False)

        return {
            "success": True,
            "model_name": safe_name,
            "task": normalized_task,
            "export_dir": str(export_dir),
            "model_path": str(destination),
            "metadata_path": str(metadata_path),
            "checksum": model_checksum,
            "model_size_bytes": metadata["model_size_bytes"],
        }

    @staticmethod
    def _get_size(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size

        return sum(
            file.stat().st_size
            for file in path.rglob("*")
            if file.is_file()
        )

    def export_best_model(
        self,
        training_result: dict,
        model_name: str,
        task: str,
        framework: str = "pytorch",
        metrics: Optional[dict] = None,
        model_config: Optional[dict] = None,
        class_names: Optional[list] = None,
        description: str = "",
        version: str = "1.0.0",
    ) -> dict:
        """Export the best checkpoint returned by a trainer."""
        if not isinstance(training_result, dict):
            raise ValueError("Training result must be a dictionary.")

        model_path = (
            training_result.get("best_model_path")
            or training_result.get("model_path")
            or training_result.get("checkpoint_path")
        )

        if not model_path:
            raise ValueError(
                "Training result does not contain a best model path."
            )

        final_metrics = metrics

        if final_metrics is None:
            final_metrics = training_result.get("metrics", {})

        final_config = model_config

        if final_config is None:
            final_config = training_result.get("model_config", {})

        return self.export_model(
            model_path=model_path,
            model_name=model_name,
            task=task,
            framework=framework,
            metrics=final_metrics,
            model_config=final_config,
            class_names=class_names,
            description=description,
            version=version,
        )

    @staticmethod
    def load_metadata(export_path: str | Path) -> dict:
        """Load metadata from an export directory or metadata file."""
        path = Path(export_path)

        if path.is_dir():
            path = path / "model_metadata.json"

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {path}")

        with path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        if not isinstance(metadata, dict):
            raise ValueError("Invalid model metadata format.")

        return metadata

    def verify_export(self, export_path: str | Path) -> dict:
        """Verify model artifact, metadata, size, and optional checksum."""
        export_dir = Path(export_path)

        if export_dir.is_file() and export_dir.name == "model_metadata.json":
            export_dir = export_dir.parent

        if not export_dir.exists() or not export_dir.is_dir():
            return {
                "valid": False,
                "errors": ["Export directory does not exist."],
            }

        metadata_path = export_dir / "model_metadata.json"

        if not metadata_path.exists():
            return {
                "valid": False,
                "errors": ["model_metadata.json is missing."],
            }

        try:
            metadata = self.load_metadata(metadata_path)
        except (json.JSONDecodeError, OSError, ValueError) as error:
            return {
                "valid": False,
                "errors": [f"Could not read metadata: {error}"],
            }

        model_file = metadata.get("model_file")

        if not isinstance(model_file, str) or not model_file:
            return {
                "valid": False,
                "errors": ["Metadata does not contain a valid model_file."],
            }

        model_path = (export_dir / model_file).resolve()

        # Prevent metadata from referencing files outside the export folder.
        try:
            model_path.relative_to(export_dir.resolve())
        except ValueError:
            return {
                "valid": False,
                "errors": ["Model path points outside the export directory."],
            }

        if not model_path.exists():
            return {
                "valid": False,
                "errors": ["Exported model artifact is missing."],
            }

        if model_path.is_file() and model_path.stat().st_size == 0:
            return {
                "valid": False,
                "errors": ["Exported model file is empty."],
            }

        actual_size = self._get_size(model_path)
        expected_size = metadata.get("model_size_bytes")

        if expected_size is not None and actual_size != expected_size:
            return {
                "valid": False,
                "errors": ["Model artifact size does not match metadata."],
            }

        expected_checksum = metadata.get("sha256")

        if expected_checksum:
            actual_checksum = self.calculate_checksum(model_path)

            if actual_checksum != expected_checksum:
                return {
                    "valid": False,
                    "errors": ["Model checksum verification failed."],
                }

        return {
            "valid": True,
            "errors": [],
            "model_name": metadata.get("model_name"),
            "task": metadata.get("task"),
            "model_path": str(model_path),
            "metadata_path": str(metadata_path),
            "model_size_bytes": actual_size,
            "checksum_verified": bool(expected_checksum),
        }

    def get_export_summary(self) -> dict:
        """List valid and invalid model export directories."""
        exports = []

        for directory in sorted(self.output_dir.iterdir()):
            if not directory.is_dir():
                continue

            verification = self.verify_export(directory)

            exports.append({
                "name": directory.name,
                "valid": verification["valid"],
                "task": verification.get("task"),
                "model_path": verification.get("model_path"),
                "errors": verification["errors"],
            })

        return {
            "total_exports": len(exports),
            "valid_exports": sum(item["valid"] for item in exports),
            "invalid_exports": sum(not item["valid"] for item in exports),
            "exports": exports,
        }