"""Regression model comparison.

Author: HAMAILI Ahmed-Imad
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import SVR

from .config import RANDOM_STATE


def _optional_xgboost_model():
    """Return an XGBoost regressor when the dependency is installed."""
    try:
        from xgboost import XGBRegressor
    except Exception:
        return None
    return XGBRegressor(n_estimators=100, random_state=RANDOM_STATE)


def compare_regression_models(features, target) -> pd.DataFrame:
    """Train several regressors and return RMSE/R² results."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.1, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "SVR": SVR(kernel="rbf"),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
    }

    xgb_model = _optional_xgboost_model()
    if xgb_model is not None:
        models["XGBoost"] = xgb_model

    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        rows.append({
            "model": name,
            "rmse": mean_squared_error(y_test, prediction, squared=False),
            "r2": r2_score(y_test, prediction),
        })

    return pd.DataFrame(rows).sort_values("rmse")


def validate_with_pca(features, target) -> pd.DataFrame:
    """Run a PCA-based validation step to reduce dimensionality before modelling."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Random Forest + PCA": Pipeline([
            ("pca", PCA(n_components=10)),
            ("model", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)),
        ]),
        "Ridge + PCA": Pipeline([
            ("pca", PCA(n_components=10)),
            ("model", Ridge(alpha=1.0)),
        ]),
    }

    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=5, scoring="r2")
        model.fit(x_train, y_train)
        rows.append({
            "model": name,
            "cv_r2_mean": scores.mean(),
            "cv_r2_std": scores.std(),
            "test_r2": model.score(x_test, y_test),
        })

    return pd.DataFrame(rows)
