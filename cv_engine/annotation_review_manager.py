
from pathlib import Path
from datetime import datetime, timezone
import json
import os

from cv_engine.annotation_manager import AnnotationManager


class AnnotationReviewManager:
    """
    Review and manually correct YOLO detection annotations.

    Features:
    - List dataset images.
    - Load image annotations.
    - Add, update and delete bounding boxes.
    - Save corrected YOLO labels.
    - Track reviewed and unreviewed images.
    - Generate review summaries.
    """

    SPLITS = ("train", "val", "test")

    def __init__(self, dataset_dir, class_names=None):
        self.dataset_dir = Path(dataset_dir).resolve()

        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_dir}"
            )

        if not self.dataset_dir.is_dir():
            raise NotADirectoryError(
                "Dataset path must be a directory."
            )

        self.class_names = list(class_names or [])
        self.state_path = self.dataset_dir / "annotation_review.json"

        self.current_image = None
        self.manager = AnnotationManager(
            class_names=self.class_names
        )

        self.review_state = self._load_review_state()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _atomic_json_write(path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = path.with_name(path.name + ".tmp")

        try:
            temp_path.write_text(
                json.dumps(data, indent=4, ensure_ascii=False),
                encoding="utf-8"
            )
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _load_review_state(self):
        if not self.state_path.exists():
            return {
                "version": 1,
                "images": {}
            }

        try:
            data = json.loads(
                self.state_path.read_text(encoding="utf-8")
            )

            if not isinstance(data, dict):
                raise ValueError("Invalid review state.")

            images = data.get("images", {})

            if not isinstance(images, dict):
                raise ValueError("Invalid review image records.")

            return {
                "version": 1,
                "images": images
            }

        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Review state file is corrupted: {exc}"
            ) from exc

    def _save_review_state(self):
        self._atomic_json_write(
            self.state_path,
            self.review_state
        )

    def _safe_dataset_path(self, path):
        path = Path(path)

        if not path.is_absolute():
            path = self.dataset_dir / path

        resolved = path.resolve()

        try:
            resolved.relative_to(self.dataset_dir)
        except ValueError:
            raise ValueError(
                "Path must remain inside the dataset directory."
            )

        return resolved

    def _get_label_path(self, image_path):
        image_path = self._safe_dataset_path(image_path)

        try:
            relative = image_path.relative_to(
                self.dataset_dir / "images"
            )
        except ValueError:
            raise ValueError(
                "Image must be inside the dataset images directory."
            )

        if relative.parts[0] not in self.SPLITS:
            raise ValueError("Invalid dataset split.")

        return (
            self.dataset_dir
            / "labels"
            / relative.parent
            / f"{image_path.stem}.txt"
        )

    def list_images(self, split=None):
        """List dataset images with their review status."""

        if split is not None and split not in self.SPLITS:
            raise ValueError(
                "split must be train, val, test or None."
            )

        image_root = self.dataset_dir / "images"

        if not image_root.is_dir():
            raise FileNotFoundError(
                "Dataset images directory not found."
            )

        splits = [split] if split else list(self.SPLITS)
        results = []

        extensions = {
            ".jpg", ".jpeg", ".png", ".bmp",
            ".webp", ".tif", ".tiff"
        }

        for split_name in splits:
            folder = image_root / split_name

            if not folder.is_dir():
                continue

            for image_path in sorted(
                folder.rglob("*"),
                key=lambda item: str(item).lower()
            ):
                if (
                    not image_path.is_file()
                    or image_path.suffix.lower() not in extensions
                ):
                    continue

                relative = image_path.relative_to(
                    self.dataset_dir
                ).as_posix()

                record = self.review_state["images"].get(
                    relative, {}
                )

                results.append({
                    "image": relative,
                    "image_path": str(image_path),
                    "label_path": str(
                        self._get_label_path(image_path)
                    ),
                    "split": split_name,
                    "reviewed": bool(record.get("reviewed", False)),
                    "updated_at": record.get("updated_at")
                })

        return results

    def load_image(self, image_path):
        """Load one image's annotations into the manager."""

        image_path = self._safe_dataset_path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        label_path = self._get_label_path(image_path)

        self.manager.clear_annotations()

        if label_path.exists():
            self.manager.load_yolo_annotations(label_path)

        self.current_image = image_path

        relative = image_path.relative_to(
            self.dataset_dir
        ).as_posix()

        record = self.review_state["images"].get(
            relative, {}
        )

        return {
            "image_path": str(image_path),
            "label_path": str(label_path),
            "annotations": self.manager.get_annotations(),
            "annotation_summary": self.manager.get_summary(),
            "reviewed": bool(record.get("reviewed", False)),
            "class_names": list(self.class_names)
        }

    def _require_current_image(self):
        if self.current_image is None:
            raise RuntimeError(
                "Load an image before editing annotations."
            )

        if not self.current_image.is_file():
            raise FileNotFoundError(
                "Current image no longer exists."
            )

    def add_bbox(
        self,
        class_id,
        x_center,
        y_center,
        width,
        height
    ):
        self._require_current_image()

        return self.manager.add_bbox(
            class_id,
            x_center,
            y_center,
            width,
            height
        )

    def update_annotation(self, index, **updates):
        self._require_current_image()

        return self.manager.update_annotation(
            index,
            **updates
        )

    def delete_annotation(self, index):
        self._require_current_image()

        return self.manager.delete_annotation(index)

    def get_current_annotations(self):
        self._require_current_image()

        return self.manager.get_annotations()

    def save_annotations(self, mark_reviewed=True):
        """Save corrected labels and optionally mark image reviewed."""

        self._require_current_image()

        label_path = self._get_label_path(
            self.current_image
        )

        class_count = (
            len(self.class_names)
            if self.class_names
            else None
        )

        result = self.manager.save_yolo_annotations(
            label_path,
            class_count=class_count
        )

        relative = self.current_image.relative_to(
            self.dataset_dir
        ).as_posix()

        previous = self.review_state["images"].get(
            relative, {}
        )

        self.review_state["images"][relative] = {
            "reviewed": bool(mark_reviewed),
            "updated_at": self._now(),
            "annotations_count": len(
                self.manager.get_annotations()
            ),
            "label_path": str(label_path.relative_to(
                self.dataset_dir
            ).as_posix()),
            "review_count": previous.get("review_count", 0) + (
                1 if mark_reviewed else 0
            )
        }

        self._save_review_state()

        result["reviewed"] = bool(mark_reviewed)
        result["image"] = relative

        return result

    def mark_reviewed(self, image_path, reviewed=True):
        """Change review status without modifying annotation labels."""

        image_path = self._safe_dataset_path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        self._get_label_path(image_path)

        relative = image_path.relative_to(
            self.dataset_dir
        ).as_posix()

        previous = self.review_state["images"].get(
            relative, {}
        )

        self.review_state["images"][relative] = {
            **previous,
            "reviewed": bool(reviewed),
            "updated_at": self._now()
        }

        self._save_review_state()

        return {
            "image": relative,
            "reviewed": bool(reviewed)
        }

    def get_review_summary(self):
        """Return reviewed/unreviewed image counts."""

        images = self.list_images()

        total = len(images)
        reviewed = sum(
            item["reviewed"] for item in images
        )

        unreviewed = total - reviewed

        return {
            "total_images": total,
            "reviewed_images": reviewed,
            "unreviewed_images": unreviewed,
            "completion_percentage": (
                round(reviewed / total * 100, 2)
                if total else 0.0
            ),
            "complete": total > 0 and unreviewed == 0,
            "state_path": str(self.state_path)
        }

    def get_unreviewed_images(self, split=None):
        return [
            item for item in self.list_images(split)
            if not item["reviewed"]
        ]

    def reset_review_status(self, image_path):
        return self.mark_reviewed(
            image_path,
            reviewed=False
        )
