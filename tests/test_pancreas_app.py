"""Minimal tests for pancreas_app."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_data import sample_data_dir

root = sample_data_dir()
os.environ.setdefault("PANCREAS_DATA_DIR", str(root))
os.environ.setdefault("PANCREAS_LANG", "en")

import pandas as pd

import pancreas_app as app


MODES = list(app.ATLAS.keys())


class TestPancreasApp(unittest.TestCase):
    def test_load_atlas_returns_dataframe(self):
        for mode in MODES:
            df = app.load_atlas(mode)
            self.assertIsInstance(df, pd.DataFrame)
            self.assertIn("Id", df.columns)
            self.assertGreater(len(df), 0)

    def test_cached_atlas_caches(self):
        mode = MODES[0]
        a = app.cached_atlas(mode)
        b = app.cached_atlas(mode)
        self.assertIs(a, b)

    def test_missing_data_message_none_when_present(self):
        self.assertIsNone(app._missing_data_message())

    def test_missing_data_message_when_missing(self):
        original = dict(app.ATLAS)
        try:
            app.ATLAS.clear()
            app.ATLAS["m"] = "/no/such/file.xlsx"
            msg = app._missing_data_message()
            self.assertIsNotNone(msg)
            self.assertIn("no/such/file.xlsx", msg)
        finally:
            app.ATLAS.clear()
            app.ATLAS.update(original)

    def test_train_model_classification(self):
        mode = MODES[0]
        metrics, fig = app.train_model(mode, "classification")
        self.assertIsInstance(metrics, str)
        self.assertIn("Accuracy", metrics)
        self.assertIsNotNone(fig)

    def test_train_model_regression(self):
        mode = MODES[0]
        metrics, fig = app.train_model(mode, "regression")
        self.assertIsInstance(metrics, str)
        self.assertIn("MAE", metrics)
        self.assertIsNotNone(fig)

    def test_train_model_no_patient_data(self):
        with tempfile.TemporaryDirectory() as td:
            app.PATIENT_DATA_PATHS[:] = [os.path.join(td, "none.xlsx")]
            try:
                metrics, fig = app.train_model(MODES[0], "classification")
                self.assertIsNone(fig)
                low = metrics.lower()
                self.assertTrue("not found" in low or "не найден" in low)
            finally:
                app.PATIENT_DATA_PATHS[:] = [
                    os.path.join(app.DATA_DIR, "Patient level data.xlsx"),
                    os.path.join(app.BASE_DIR, "Patient level data.xlsx"),
                ]


if __name__ == "__main__":
    unittest.main()
