# Air Quality ML Analysis

**Author:** HAMAILI Ahmed-Imad

Python analysis of the UCI Air Quality dataset using exploratory visualisation, K-Means clustering and regression models.

The project started from a notebook that explored air-pollution sensor measurements and compared several machine learning models for predicting `C6H6(GT)`, the benzene concentration variable. The cleaned repository keeps the notebook, separates the reusable code into Python modules, adds result files, and documents the interpretation of the unusually high regression scores.

## What the project does

- loads the UCI Air Quality dataset
- keeps numeric sensor and environmental variables
- handles invalid sensor placeholders such as `-200`
- visualises distributions and feature correlations
- applies K-Means clustering on standardised measurements
- projects clusters with PCA
- compares several regression models for `C6H6(GT)` prediction
- reports RMSE and R² scores
- adds a PCA validation step to check whether the result remains stable after dimensionality reduction

## Project structure

```txt
air-quality-ml-analysis/
├── notebooks/
│   └── air_quality_analysis_original.ipynb
├── src/air_quality_ml/
│   ├── data.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── regression.py
│   └── plots.py
├── scripts/
│   └── run_analysis.py
├── results/
│   ├── model_comparison.csv
│   ├── pca_validation.csv
│   └── analysis-summary.md
├── docs/
│   ├── figures/
│   └── notebook_outputs/
└── requirements.txt
```

## Analysis workflow

![Analysis workflow](docs/figures/analysis-workflow.png)

## Regression results

The notebook compared Linear Regression, Random Forest, Gradient Boosting, XGBoost, SVR and KNN Regressor.

| Model | RMSE | R² |
|---|---:|---:|
| Random Forest | 0.118622 | 0.999991 |
| Gradient Boosting | 0.133432 | 0.999988 |
| XGBoost | 0.222493 | 0.999967 |
| KNN Regressor | 0.839883 | 0.999535 |
| Linear Regression | 1.218602 | 0.999022 |
| SVR | 8.488433 | 0.952544 |

![RMSE comparison](docs/figures/model-rmse-comparison.png)

![R2 comparison](docs/figures/model-r2-comparison.png)

## Important interpretation note

The results are strong, but they should not be overclaimed. The target variable `C6H6(GT)` is highly correlated with several sensor responses in the dataset. Because of this, the models can predict it very accurately from related measurements.

This makes the project useful as a machine learning and data-analysis exercise, especially for model comparison and clustering, but it should not be presented as a complete real-world forecasting system.

![Result interpretation](docs/figures/result-interpretation-note.png)

## PCA validation

A PCA validation step was added to check if the models still perform well after reducing the feature space.

| Model | Cross-validation R² mean | Cross-validation R² std | Test R² |
|---|---:|---:|---:|
| Random Forest + PCA | 0.9997 | 0.0001 | 0.9998 |
| Ridge + PCA | 0.9919 | 0.0007 | 0.9919 |

![PCA validation](docs/figures/pca-validation-summary.png)

## Original notebook outputs

The original notebook figures are kept in `docs/notebook_outputs/` for traceability.

![Original correlation matrix](docs/notebook_outputs/original-correlation-matrix.png)

![Original PCA clusters](docs/notebook_outputs/original-pca-clusters.png)

## Run the project

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
PYTHONPATH=src python scripts/run_analysis.py
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python scripts/run_analysis.py
```

If you already have the dataset as a CSV file:

```bash
PYTHONPATH=src python scripts/run_analysis.py --csv data/air_quality.csv
```

## Repository description

```txt
Python analysis of the UCI Air Quality dataset with exploratory visualisation, K-Means clustering, regression models and careful interpretation of high-scoring results.
```

## Suggested topics

```txt
python
machine-learning
data-analysis
air-quality
clustering
kmeans
regression
pca
scikit-learn
uci-dataset
```
