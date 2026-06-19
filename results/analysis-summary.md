# Result interpretation

Author: HAMAILI Ahmed-Imad

The original notebook produced very high regression scores for C6H6(GT) prediction. The best model in the comparison was Random Forest, with an RMSE close to 0.12 and an R² score close to 1.0.

These results are good enough to keep the project, but they should be documented honestly. The target variable is strongly related to several sensor variables, so the task is easier than a real future air-quality forecasting problem. The project is therefore presented as an exploratory machine learning analysis with clustering, regression and result interpretation, not as a production forecasting service.

The PCA validation step keeps the result stable while reducing dimensionality, which makes the analysis more credible than only reporting a single train/test split.
