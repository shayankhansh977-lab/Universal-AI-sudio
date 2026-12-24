
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dl_engine.preprocessing import (
    DataPreprocessor,
    PreprocessingError,
)


class TestDataPreprocessor(unittest.TestCase):

    def setUp(self):
        self.processor = DataPreprocessor(random_state=42)

    def make_classification_data(self, rows=100):
        rng = np.random.default_rng(42)

        return pd.DataFrame({
            "age": rng.integers(18, 60, rows),
            "salary": rng.integers(20000, 100000, rows),
            "city": [
                "Karachi" if i % 2 == 0 else "Lahore"
                for i in range(rows)
            ],
            "purchased": [
                "yes" if i % 2 == 0 else "no"
                for i in range(rows)
            ],
        })

    def test_clean_tabular_removes_duplicates(self):
        df = pd.DataFrame({
            "age": [20, 25, 20],
            "city": ["Karachi", "Lahore", "Karachi"],
        })

        cleaned, report = self.processor.clean_tabular(df)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(report["duplicates_removed"], 1)

    def test_clean_tabular_removes_empty_columns(self):
        df = pd.DataFrame({
            "age": [20, 25, 30],
            "empty": [None, None, None],
        })

        cleaned, report = self.processor.clean_tabular(df)

        self.assertNotIn("empty", cleaned.columns)
        self.assertIn("empty", report["empty_columns_removed"])

    def test_clean_tabular_preserves_missing_values(self):
        df = pd.DataFrame({
            "age": [20, None, 30],
            "salary": [100, 200, 300],
        })

        cleaned, report = self.processor.clean_tabular(df)

        self.assertEqual(int(cleaned["age"].isna().sum()), 1)
        self.assertEqual(report["missing_values_remaining"], 1)

    def test_detect_classification(self):
        target = pd.Series(["yes", "no", "yes", "no"])

        result = self.processor.detect_task_type(target)

        self.assertEqual(result, "classification")

    def test_detect_regression(self):
        target = pd.Series(range(100))

        result = self.processor.detect_task_type(target)

        self.assertEqual(result, "regression")

    def test_explicit_task_type(self):
        target = pd.Series([1, 2, 3, 4])

        result = self.processor.detect_task_type(
            target,
            requested_task="regression",
        )

        self.assertEqual(result, "regression")

    def test_classification_preprocessing(self):
        df = self.make_classification_data()

        result = self.processor.prepare_tabular(
            df,
            target_column="purchased",
            task_type="classification",
        )

        self.assertEqual(result["task_type"], "classification")
        self.assertEqual(result["X_train"].ndim, 2)
        self.assertEqual(len(result["X_train"]), 70)
        self.assertEqual(len(result["X_validation"]), 10)
        self.assertEqual(len(result["X_test"]), 20)
        self.assertEqual(len(result["classes"]), 2)

    def test_target_is_not_used_as_feature(self):
        df = self.make_classification_data()

        result = self.processor.prepare_tabular(
            df,
            target_column="purchased",
        )

        self.assertNotIn(
            "purchased",
            result["feature_columns"],
        )

    def test_missing_feature_values_are_imputed(self):
        df = self.make_classification_data()

        df.loc[0:10, "age"] = np.nan
        df.loc[11:15, "city"] = None

        result = self.processor.prepare_tabular(
            df,
            target_column="purchased",
            task_type="classification",
        )

        self.assertFalse(np.isnan(result["X_train"]).any())
        self.assertFalse(np.isnan(result["X_validation"]).any())
        self.assertFalse(np.isnan(result["X_test"]).any())

    def test_regression_preprocessing(self):
        rng = np.random.default_rng(42)

        df = pd.DataFrame({
            "area": rng.integers(500, 3000, 100),
            "bedrooms": rng.integers(1, 6, 100),
            "price": np.linspace(1000000, 10000000, 100),
        })

        result = self.processor.prepare_tabular(
            df,
            target_column="price",
            task_type="regression",
        )

        self.assertEqual(result["task_type"], "regression")
        self.assertIsNone(result["target_encoder"])
        self.assertEqual(result["y_train"].dtype, np.float32)

    def test_missing_target_rows_are_removed(self):
        df = self.make_classification_data()
        df.loc[0:4, "purchased"] = None

        result = self.processor.prepare_tabular(
            df,
            target_column="purchased",
            task_type="classification",
        )

        self.assertEqual(
            result["report"]["rows_removed_missing_target"],
            5,
        )

    def test_data_leakage_protection(self):
        # All feature values are unique, so cleaning will not
        # remove rows as duplicates.
        df = pd.DataFrame({
            "feature": list(range(19)) + [1000],
            "target": [
                "A" if i % 2 == 0 else "B"
                for i in range(20)
            ],
        })

        result = self.processor.prepare_tabular(
            df,
            target_column="target",
            task_type="classification",
            test_size=0.2,
            validation_size=0.2,
            scaling=True,
        )

        numeric_pipeline = (
            result["preprocessor"].named_transformers_["numeric"]
        )

        fitted_scaler = numeric_pipeline.named_steps["scaler"]

        full_dataset_mean = df["feature"].mean()
        training_mean = fitted_scaler.mean_[0]

        # Scaler must not use the full dataset statistics.
        self.assertNotAlmostEqual(
            float(training_mean),
            float(full_dataset_mean),
        )

    def test_invalid_target_column(self):
        df = self.make_classification_data()

        with self.assertRaises(PreprocessingError):
            self.processor.prepare_tabular(
                df,
                target_column="wrong_column",
            )

    def test_invalid_task_type(self):
        df = self.make_classification_data()

        with self.assertRaises(PreprocessingError):
            self.processor.prepare_tabular(
                df,
                target_column="purchased",
                task_type="unknown",
            )

    def test_image_preprocessing(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest("TensorFlow is not installed.")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = []

            for class_id, class_name in enumerate(["cats", "dogs"]):
                class_dir = root / class_name
                class_dir.mkdir()

                for index in range(10):
                    image_path = class_dir / f"{index}.jpg"

                    Image.new(
                        "RGB",
                        (100 + index, 80),
                        color=(class_id * 100, 50, 100),
                    ).save(image_path)

                    images.append({
                        "path": str(image_path),
                        "label": class_id,
                    })

            image_data = {
                "images": images,
                "class_names": ["cats", "dogs"],
            }

            result = self.processor.prepare_image_datasets(
                image_data,
                image_size=(64, 64),
                batch_size=4,
                augment=True,
            )

            batch_images, batch_labels = next(
                iter(result["train_dataset"])
            )

            self.assertEqual(
                tuple(batch_images.shape[1:]),
                (64, 64, 3),
            )

            self.assertEqual(batch_images.dtype, tf.float32)
            self.assertEqual(batch_labels.dtype, tf.int32)

            self.assertGreaterEqual(
                float(tf.reduce_min(batch_images)),
                0.0,
            )

            self.assertLessEqual(
                float(tf.reduce_max(batch_images)),
                1.0,
            )

            self.assertEqual(result["num_classes"], 2)


if __name__ == "__main__":
    unittest.main()
