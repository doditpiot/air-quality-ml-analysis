"""Run the complete Air Quality analysis pipeline.

Author: HAMAILI Ahmed-Imad
"""

from __future__ import annotations

import argparse
from pathlib import Path

from air_quality_ml.data import load_air_quality_data
from air_quality_ml.preprocessing import build_regression_matrix, scale_features, select_numeric_features
from air_quality_ml.regression import compare_regression_models, validate_with_pca
from air_quality_ml.plots import save_model_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Air Quality clustering and regression analysis.")
    parser.add_argument("--csv", default=None, help="Optional local CSV file. If omitted, the UCI dataset is fetched.")
    parser.add_argument("--results", default="results", help="Output directory for result CSV files.")
    parser.add_argument("--figures", default="docs/figures", help="Output directory for generated figures.")
    args = parser.parse_args()

    results_dir = Path(args.results)
    figures_dir = Path(args.figures)
    results_dir.mkdir(parents=True, exist_ok=True)

    data = load_air_quality_data(args.csv)
    numeric = select_numeric_features(data)
    features, target = build_regression_matrix(numeric)
    features_scaled, _ = scale_features(features)

    model_results = compare_regression_models(features, target)
    validation_results = validate_with_pca(features, target)

    model_results.to_csv(results_dir / "model_comparison.csv", index=False)
    validation_results.to_csv(results_dir / "pca_validation.csv", index=False)
    save_model_comparison(model_results, figures_dir)

    print("Model comparison:")
    print(model_results.to_string(index=False))
    print("\nPCA validation:")
    print(validation_results.to_string(index=False))


if __name__ == "__main__":
    main()
