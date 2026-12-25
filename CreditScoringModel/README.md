# Credit Scoring Model

Loan default prediction built for the CodeAlpha Machine Learning internship (Task 1).

## Results
Best model: **XGBoost** (test ROC-AUC 0.9467). Test set: 6,483 applications.

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Brier | Accuracy | Precision | Recall | F1-Score | Specificity | Balanced Accuracy | MCC | Threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.9496 | 0.9467 | 0.9024 | 0.0653 | 0.9321 | 0.9223 | 0.7532 | 0.8292 | 0.9822 | 0.8677 | 0.7937 | 0.6653 |
| LightGBM | 0.9478 | 0.9462 | 0.9032 | 0.0621 | 0.9344 | 0.9413 | 0.7468 | 0.8329 | 0.987 | 0.8669 | 0.801 | 0.6898 |
| Random Forest | 0.9347 | 0.9327 | 0.8877 | 0.0576 | 0.9315 | 0.9443 | 0.7299 | 0.8234 | 0.988 | 0.8589 | 0.7917 | 0.4379 |
| Decision Tree | 0.9138 | 0.9043 | 0.8481 | 0.0664 | 0.9144 | 0.8685 | 0.7172 | 0.7856 | 0.9696 | 0.8434 | 0.738 | 0.3774 |
| Logistic Regression | 0.881 | 0.878 | 0.7312 | 0.1351 | 0.8579 | 0.668 | 0.6968 | 0.6821 | 0.9031 | 0.7999 | 0.5909 | 0.6572 |

## Note on lender-assigned features
The model uses `loan_grade` and `loan_int_rate`, which the lender sets after its own risk assessment.
It therefore fits reviewing loans that are already graded and priced. Using applicant data only,
test ROC-AUC is 0.9029 instead of 0.9467.

![Model comparison](figures/model_comparison.png)
![ROC and PR curves](figures/roc_pr_curves.png)
![Confusion matrix](figures/confusion_matrix.png)
![Calibration curve](figures/calibration_curve.png)
![Permutation importance](figures/permutation_importance.png)
![SHAP summary (XGBoost)](figures/shap_summary.png)
![SHAP explanation of one applicant](figures/shap_waterfall.png)

## Method
Data cleaning, feature engineering, leakage-safe preprocessing pipeline, randomized search with
5-fold cross-validation, feature selection (20 of 34 features), threshold selection on
training folds, SHAP explanations, permutation importance and calibration analysis. Class weighting
was included in the hyperparameter search.

## Usage
    pip install -r requirements.txt
    python predict.py

To retrain, open `credit_scoring.ipynb` in Google Colab and run all cells.

## Dataset
[Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (32,581 records).

## Limitations
The data is simulated and has no time dimension. Real lending use would need validation on
institution data, probability calibration checks, fairness review and monitoring.
