"""Generate a small bundled pancreas dataset for tests."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample_data(root: Path) -> None:
    (root / "contrast-enhanced" / "parenchymal-organs").mkdir(parents=True, exist_ok=True)
    (root / "non-contrast-enhanced" / "parenchymal-organs").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ids = list(range(1, 21))

    def make_df():
        return pd.DataFrame({
            "Id": ids,
            "original_shape_VoxelVolume": rng.uniform(1000, 5000, len(ids)),
            "original_firstorder_Mean": rng.uniform(30, 80, len(ids)),
            "original_shape_Sphericity": rng.uniform(0.5, 0.9, len(ids)),
            "original_glcm_Contrast": rng.uniform(1, 10, len(ids)),
        })

    for p in [
        root / "contrast-enhanced" / "parenchymal-organs" / "pancreas.xlsx",
        root / "non-contrast-enhanced" / "parenchymal-organs" / "pancreas.xlsx",
    ]:
        make_df().to_excel(p, index=False)

    pd.DataFrame({
        "Patient Number ID": ids,
        "Sex": ["M", "F"] * 10,
        "Age": rng.integers(20, 60, len(ids)),
    }).to_excel(root / "Patient level data.xlsx", index=False)


def sample_data_dir() -> Path:
    root = Path(tempfile.mkdtemp(prefix="pancreas_test_data_"))
    make_sample_data(root)
    return root
