"""Preprocessing functions used by the analysis scripts.

Author: HAMAILI Ahmed-Imad
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import INVALID_SENSOR_VALUE, TARGET_COLUMN


def select_numeric_features(data: pd.DataFrame) -> pd.DataFrame:
    """Keep numeric columns and remove invalid placeholder values.

    The UCI Air Quality dataset often uses -200 as an invalid sensor value.
    These values are converted to NaN before imputation.
    """
    numeric = data.select_dtypes(include=["number"]).copy()
    numeric = numeric.replace(INVALID_SENSOR_VALUE, np.nan)
    return numeric


def build_regression_matrix(numeric_data: pd.DataFrame, target_column: str = TARGET_COLUMN):
    """Create feature and target matrices for the regression task."""
    if target_column not in numeric_data.columns:
        raise ValueError(f"Target column not found: {target_column}")

    features = numeric_data.drop(columns=[target_column])
    target = numeric_data[target_column]

    # Rows with missing target values cannot be used for supervised learning.
    valid_target = target.notna()
    features = features.loc[valid_target]
    target = target.loc[valid_target]

    imputer = SimpleImputer(strategy="median")
    features_imputed = pd.DataFrame(
        imputer.fit_transform(features),
        columns=features.columns,
        index=features.index,
    )

    return features_imputed, target


def scale_features(features: pd.DataFrame):
    """Standardize features and return both data and fitted scaler."""
    scaler = StandardScaler()
    return scaler.fit_transform(features), scaler
