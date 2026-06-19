"""Plotting helpers.

Author: HAMAILI Ahmed-Imad
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_model_comparison(results: pd.DataFrame, output_dir: str | Path) -> None:
    """Save RMSE and R² comparison charts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.bar(results["model"], results["rmse"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("RMSE, lower is better")
    plt.title("Regression model comparison")
    plt.tight_layout()
    plt.savefig(output / "model-rmse-comparison.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(results["model"], results["r2"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("R² score")
    plt.title("Regression R² comparison")
    plt.tight_layout()
    plt.savefig(output / "model-r2-comparison.png", dpi=180)
    plt.close()
