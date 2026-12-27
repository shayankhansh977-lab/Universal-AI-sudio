
from pathlib import Path
from zipfile import ZipFile
import shutil
import stat

import pandas as pd


class DatasetLoaderError(Exception):
    """Dataset loading and validation error."""


class DatasetLoader:
    TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xls"}

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".webp", ".tif", ".tiff"
    }

    def __init__(
        self,
        workspace_dir="uploads/dl_datasets",
        max_zip_files=50000,
        max_zip_size_mb=2048
    ):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.max_zip_files = max_zip_files
        self.max_zip_size_bytes = max_zip_size_mb * 1024 * 1024

    def _validate_path(self, path):
        path = Path(path)

        if not path.exists():
            raise DatasetLoaderError(f"Path does not exist: {path}")

        return path.resolve()

    # --------------------------------------------------
    # FILE TYPE DETECTION
    # --------------------------------------------------

    def detect_dataset_type(self, path):
        path = self._validate_path(path)

        if path.is_file():
            ext = path.suffix.lower()

            if ext in self.TABULAR_EXTENSIONS:
                return "tabular"

            if ext == ".zip":
                return "zip"

            if ext in self.IMAGE_EXTENSIONS:
                return "image"

            raise DatasetLoaderError(f"Unsupported format: {ext}")

        files = list(path.rglob("*"))

        has_images = any(
            f.is_file() and f.suffix.lower() in self.IMAGE_EXTENSIONS
            for f in files
        )

        has_tabular = any(
            f.is_file() and f.suffix.lower() in self.TABULAR_EXTENSIONS
            for f in files
        )

        if has_images and has_tabular:
            return "mixed"

        if has_images:
            return "image"

        if has_tabular:
            return "tabular"

        raise DatasetLoaderError("No supported dataset files found.")

    # --------------------------------------------------
    # ZIP EXTRACTION
    # --------------------------------------------------

    def extract_zip(self, zip_path, destination=None):
        zip_path = self._validate_path(zip_path)

        if zip_path.suffix.lower() != ".zip":
            raise DatasetLoaderError("Expected a ZIP archive.")

        if destination is None:
            destination = (
                self.workspace_dir / f"{zip_path.stem}_extracted"
            )

        destination = Path(destination).resolve()

        if destination in {
            self.workspace_dir.resolve(),
            Path(destination.anchor)
        }:
            raise DatasetLoaderError("Unsafe extraction destination.")

        if destination.exists():
            shutil.rmtree(destination)

        destination.mkdir(parents=True, exist_ok=True)

        try:
            with ZipFile(zip_path, "r") as archive:
                members = archive.infolist()

                if len(members) > self.max_zip_files:
                    raise DatasetLoaderError("Too many files in ZIP.")

                total_size = sum(item.file_size for item in members)

                if total_size > self.max_zip_size_bytes:
                    raise DatasetLoaderError(
                        "ZIP uncompressed size exceeds allowed limit."
                    )

                for item in members:
                    if item.is_dir():
                        continue

                    unix_mode = (item.external_attr >> 16) & 0o170000

                    if unix_mode == stat.S_IFLNK:
                        raise DatasetLoaderError(
                            "Symbolic links are not allowed in ZIP."
                        )

                    target = (destination / item.filename).resolve()

                    try:
                        target.relative_to(destination)
                    except ValueError:
                        raise DatasetLoaderError(
                            "Unsafe ZIP path detected."
                        )

                    target.parent.mkdir(parents=True, exist_ok=True)

                    with archive.open(item) as source:
                        with open(target, "wb") as output:
                            shutil.copyfileobj(source, output)

            return destination

        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    # --------------------------------------------------
    # TABULAR DATA
    # --------------------------------------------------

    def load_tabular(self, file_path):
        file_path = self._validate_path(file_path)

        if not file_path.is_file():
            raise DatasetLoaderError("Expected a tabular file.")

        ext = file_path.suffix.lower()

        try:
            if ext == ".csv":
                try:
                    dataframe = pd.read_csv(
                        file_path,
                        sep=None,
                        engine="python",
                        encoding="utf-8-sig"
                    )
                except UnicodeDecodeError:
                    dataframe = pd.read_csv(
                        file_path,
                        sep=None,
                        engine="python",
                        encoding="latin-1"
                    )

            elif ext in {".xlsx", ".xls"}:
                dataframe = pd.read_excel(file_path)

            else:
                raise DatasetLoaderError(
                    f"Unsupported tabular format: {ext}"
                )

            if dataframe.empty:
                raise DatasetLoaderError("Dataset is empty.")

            return dataframe

        except DatasetLoaderError:
            raise

        except Exception as error:
            raise DatasetLoaderError(
                f"Tabular loading failed: {error}"
            ) from error

    def analyze_tabular(self, dataframe):
        if not isinstance(dataframe, pd.DataFrame):
            raise DatasetLoaderError("Expected a DataFrame.")

        if dataframe.empty:
            raise DatasetLoaderError("Cannot analyze empty data.")

        details = []

        for column in dataframe.columns:
            series = dataframe[column]

            details.append({
                "column": str(column),
                "dtype": str(series.dtype),
                "missing_values": int(series.isna().sum()),
                "missing_percentage": round(
                    float(series.isna().mean() * 100), 2
                ),
                "unique_values": int(series.nunique()),
                "is_numeric": bool(
                    pd.api.types.is_numeric_dtype(series)
                )
            })

        return {
            "dataset_type": "tabular",
            "rows": int(len(dataframe)),
            "columns": int(len(dataframe.columns)),
            "column_names": [str(c) for c in dataframe.columns],
            "missing_values": int(dataframe.isna().sum().sum()),
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "memory_usage_mb": round(
                dataframe.memory_usage(deep=True).sum()
                / (1024 * 1024), 2
            ),
            "columns_details": details,
            "preview": dataframe.head(5).to_dict(orient="records")
        }

    # --------------------------------------------------
    # IMAGE HELPERS
    # --------------------------------------------------

    def _has_images(self, directory, recursive=True):
        directory = Path(directory)

        if not directory.is_dir():
            return False

        iterator = (
            directory.rglob("*") if recursive
            else directory.iterdir()
        )

        return any(
            item.is_file()
            and item.suffix.lower() in self.IMAGE_EXTENSIONS
            for item in iterator
        )

    def _find_image_root(self, directory):
        """
        Find the directory containing class folders.

        Supports wrapper directories and single-class datasets.
        """

        directory = Path(directory).resolve()

        if not directory.is_dir():
            raise DatasetLoaderError("Image root must be a directory.")

        current = directory

        while True:
            entries = list(current.iterdir())

            direct_images = [
                item for item in entries
                if item.is_file()
                and item.suffix.lower() in self.IMAGE_EXTENSIONS
            ]

            if direct_images:
                return current

            subdirectories = sorted(
                item for item in entries if item.is_dir()
            )

            if not subdirectories:
                return current

            # A folder with direct images is a class folder,
            # even when it is the only class.
            direct_image_folders = [
                folder for folder in subdirectories
                if self._has_images(folder, recursive=False)
            ]

            if direct_image_folders:
                return current

            # Detect class folders containing nested images.
            recursive_candidates = [
                folder for folder in subdirectories
                if self._has_images(folder, recursive=True)
            ]

            if len(recursive_candidates) >= 2:
                return current

            if len(recursive_candidates) == 1:
                current = recursive_candidates[0]
                continue

            return current

    # --------------------------------------------------
    # IMAGE DATASET
    # --------------------------------------------------

    def load_image_dataset(self, directory):
        directory = self._validate_path(directory)

        if not directory.is_dir():
            raise DatasetLoaderError(
                "Image dataset must be a directory."
            )

        try:
            from PIL import Image
        except ImportError as error:
            raise DatasetLoaderError(
                "Install Pillow: python -m pip install Pillow"
            ) from error

        image_root = self._find_image_root(directory)

        class_directories = sorted(
            item for item in image_root.iterdir()
            if item.is_dir()
            and self._has_images(item, recursive=True)
        )

        if not class_directories:
            raise DatasetLoaderError(
                "No class folders found. Organize images into "
                "separate class folders."
            )

        records = []
        invalid_images = []
        empty_classes = []

        for class_directory in class_directories:
            label = class_directory.name
            class_valid_count = 0

            for image_path in sorted(class_directory.rglob("*")):
                if (
                    not image_path.is_file()
                    or image_path.suffix.lower()
                    not in self.IMAGE_EXTENSIONS
                ):
                    continue

                try:
                    with Image.open(image_path) as image:
                        image.verify()

                    with Image.open(image_path) as image:
                        width, height = image.size
                        image_format = image.format

                    if width <= 0 or height <= 0:
                        raise ValueError("Invalid image dimensions.")

                    records.append({
                        "path": str(image_path.resolve()),
                        "label": label,
                        "width": int(width),
                        "height": int(height),
                        "format": str(image_format)
                    })

                    class_valid_count += 1

                except Exception as error:
                    invalid_images.append({
                        "path": str(image_path),
                        "error": str(error)
                    })

            if class_valid_count == 0:
                empty_classes.append(label)

        if not records:
            raise DatasetLoaderError("No valid images found.")

        labels = sorted({
            record["label"] for record in records
        })

        class_counts = {
            label: sum(
                record["label"] == label for record in records
            )
            for label in labels
        }

        return {
            "dataset_type": "image",
            "root_directory": str(image_root.resolve()),
            "total_images": len(records) + len(invalid_images),
            "valid_images": len(records),
            "invalid_images": len(invalid_images),
            "class_names": labels,
            "num_classes": len(labels),
            "class_counts": class_counts,
            "images": records,
            "invalid_image_details": invalid_images,
            "empty_classes": empty_classes
        }

    # --------------------------------------------------
    # MAIN ENTRY POINT
    # --------------------------------------------------

    def load_dataset(self, path, dataset_type="auto"):
        path = self._validate_path(path)

        if dataset_type == "auto":
            dataset_type = self.detect_dataset_type(path)

        if dataset_type == "zip":
            extracted = self.extract_zip(path)
            detected = self.detect_dataset_type(extracted)

            if detected == "mixed":
                raise DatasetLoaderError(
                    "ZIP contains both image and tabular datasets."
                )

            result = self.load_dataset(extracted, detected)

            result["original_zip"] = str(path)
            result["extracted_directory"] = str(extracted.resolve())

            return result

        if dataset_type == "tabular":
            if path.is_dir():
                files = sorted(
                    f for f in path.rglob("*")
                    if f.is_file()
                    and f.suffix.lower() in self.TABULAR_EXTENSIONS
                )

                if len(files) != 1:
                    raise DatasetLoaderError(
                        f"Expected one tabular file, found {len(files)}."
                    )

                path = files[0]

            dataframe = self.load_tabular(path)

            return {
                "dataset_type": "tabular",
                "file_path": str(path.resolve()),
                "dataframe": dataframe,
                "analysis": self.analyze_tabular(dataframe)
            }

        if dataset_type == "image":
            result = self.load_image_dataset(path)
            result["source_path"] = str(path.resolve())

            return result

        raise DatasetLoaderError(
            f"Unsupported dataset type: {dataset_type}"
        )
