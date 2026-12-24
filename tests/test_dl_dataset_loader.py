
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from dl_engine.dataset_loader import (
    DatasetLoader,
    DatasetLoaderError
)


class TestDatasetLoader(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.loader = DatasetLoader(
            workspace_dir=self.root / "workspace"
        )

    def tearDown(self):
        self.temp.cleanup()

    def create_image(self, path, color="red"):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color).save(path)

    def test_csv_loading(self):
        file = self.root / "data.csv"
        pd.DataFrame({
            "age": [20, 25, 30],
            "salary": [20000, 30000, 40000]
        }).to_csv(file, index=False)

        result = self.loader.load_dataset(file)

        self.assertEqual(result["dataset_type"], "tabular")
        self.assertEqual(len(result["dataframe"]), 3)

    def test_excel_loading(self):
        file = self.root / "data.xlsx"
        pd.DataFrame({
            "name": ["Ali", "Ahmed"],
            "marks": [80, 90]
        }).to_excel(file, index=False)

        result = self.loader.load_dataset(file)

        self.assertEqual(result["dataset_type"], "tabular")
        self.assertEqual(len(result["dataframe"]), 2)

    def test_tabular_analysis(self):
        # Row 2 and row 3 are actual duplicates.
        # Row 4 contains one missing value.
        dataframe = pd.DataFrame({
            "age": [20, 25, 25, None],
            "marks": [80, 90, 90, 100]
        })

        result = self.loader.analyze_tabular(dataframe)

        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["columns"], 2)
        self.assertEqual(result["missing_values"], 1)
        self.assertEqual(result["duplicate_rows"], 1)

    def test_image_dataset_loading(self):
        folder = self.root / "images"

        self.create_image(folder / "cats" / "cat1.jpg")
        self.create_image(folder / "cats" / "cat2.jpg")
        self.create_image(folder / "dogs" / "dog1.jpg", "blue")

        result = self.loader.load_dataset(folder)

        self.assertEqual(result["dataset_type"], "image")
        self.assertEqual(result["total_images"], 3)
        self.assertEqual(result["num_classes"], 2)

    def test_corrupt_image_detection(self):
        folder = self.root / "images"

        self.create_image(folder / "cats" / "valid.jpg")

        corrupt = folder / "cats" / "corrupt.jpg"
        corrupt.write_text("not a real image")

        result = self.loader.load_dataset(folder)

        self.assertEqual(result["valid_images"], 1)
        self.assertEqual(result["invalid_images"], 1)

    def test_zip_extraction(self):
        source = self.root / "source"
        source.mkdir()

        csv = source / "data.csv"
        pd.DataFrame({"x": [1, 2, 3]}).to_csv(csv, index=False)

        archive = self.root / "dataset.zip"

        with ZipFile(archive, "w") as zip_file:
            zip_file.write(csv, "data.csv")

        extracted = self.loader.extract_zip(archive)

        self.assertTrue((extracted / "data.csv").exists())

    def test_zip_dataset_loading(self):
        csv = self.root / "data.csv"
        pd.DataFrame({"marks": [50, 60, 70]}).to_csv(
            csv, index=False
        )

        archive = self.root / "dataset.zip"

        with ZipFile(archive, "w") as zip_file:
            zip_file.write(csv, "data.csv")

        result = self.loader.load_dataset(archive)

        self.assertEqual(result["dataset_type"], "tabular")
        self.assertEqual(len(result["dataframe"]), 3)

    def test_dataset_type_detection(self):
        file = self.root / "data.csv"
        pd.DataFrame({"x": [1]}).to_csv(file, index=False)

        self.assertEqual(
            self.loader.detect_dataset_type(file),
            "tabular"
        )

    def test_missing_file_error(self):
        with self.assertRaises(DatasetLoaderError):
            self.loader.load_dataset(self.root / "missing.csv")

    def test_empty_csv_error(self):
        file = self.root / "empty.csv"
        file.write_text("")

        with self.assertRaises(DatasetLoaderError):
            self.loader.load_dataset(file)

    def test_unsupported_format(self):
        file = self.root / "data.txt"
        file.write_text("hello")

        with self.assertRaises(DatasetLoaderError):
            self.loader.load_dataset(file)

    def test_zip_path_traversal_protection(self):
        archive = self.root / "unsafe.zip"

        with ZipFile(archive, "w") as zip_file:
            zip_file.writestr("../outside.txt", "unsafe")

        with self.assertRaises(DatasetLoaderError):
            self.loader.extract_zip(archive)

        self.assertFalse((self.root / "outside.txt").exists())


if __name__ == "__main__":
    unittest.main()
