"""Pytest configuration: build bundled sample data and point the app at it."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_data import sample_data_dir

root = sample_data_dir()
os.environ.setdefault("PANCREAS_DATA_DIR", str(root))
os.environ.setdefault("PANCREAS_LANG", "en")
