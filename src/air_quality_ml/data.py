"""Data loading helpers for the Air Quality dataset.

Author: HAMAILI Ahmed-Imad
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DATASET_ID


def load_air_quality_data(csv_path: Optional[str] = None) -> pd.DataFrame:
    """Load the Air Quality dataset from a local CSV file or from UCI.

    Parameters
    ----------
    csv_path:
        Optional path to a local CSV file. When it is not provided, the function
        uses ucimlrepo to download the UCI Air Quality dataset.
    """
    if csv_path:
        return pd.read_csv(Path(csv_path))

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "ucimlrepo is required when no local CSV file is provided. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    dataset = fetch_ucirepo(id=DATASET_ID)
    return dataset.data.features.copy()
