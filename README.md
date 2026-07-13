# End-to-End ML Pipeline for Customer Churn Prediction

## Objective
Build a reusable, production-ready machine learning pipeline that predicts customer churn from raw, unprocessed input data using scikit-learn's `Pipeline` API.

## Dataset
Telco Customer Churn Dataset (IBM sample dataset) — 7,043 customers, with demographic, account, and service-usage features, and a binary churn label (~27% churn rate).

## Approach
1. Cleaned the dataset, handling `TotalCharges` (loaded as string with blank entries) via numeric coercion.
2. Split into train/test (80/20, stratified on churn) before any preprocessing to avoid data leakage.
3. Built a `ColumnTransformer`-based preprocessing pipeline: median imputation + standard scaling for numeric features, most-frequent imputation + one-hot encoding for categorical features.
4. Trained and compared two models inside the same pipeline: Logistic Regression and Random Forest, both with `class_weight="balanced"` to address class imbalance.
5. Tuned both models with `GridSearchCV` (5-fold cross-validation, scored on ROC-AUC).
6. Selected the best-performing tuned model and exported the entire pipeline (preprocessing + model) with `joblib`.
7. Verified the exported pipeline works end-to-end on raw, unprocessed rows with no manual preprocessing required.

## Results

| Model | ROC-AUC (test) | Churn F1 | Churn Recall | Churn Precision |
|---|---|---|---|---|
| Logistic Regression (tuned) | 0.840 | 0.61 | 0.78 | 0.50 |
| **Random Forest (tuned)** | **0.842** | **0.63** | 0.73 | 0.55 |

Random Forest (tuned) was selected as the final model — best overall balance of precision and recall on the churn class, with comparable ROC-AUC to Logistic Regression.

Best hyperparameters (Random Forest): `n_estimators=200`, `max_depth=10`, `min_samples_split=10`.

## Key Observations (Feature Importance)
- **Tenure** is the single strongest churn predictor — newer customers churn far more than long-tenured ones.
- **Month-to-month contracts** are the second biggest risk driver; two-year contracts reduce churn risk substantially.
- Billing features (`TotalCharges`, `MonthlyCharges`) rank highly, correlated with tenure and plan tier.
- Lack of add-on services (`OnlineSecurity`, `TechSupport`, `OnlineBackup`) increases churn risk — customers without these have lower switching costs.
- Fiber optic internet and electronic check payment method also show elevated churn risk, worth flagging as a business insight (potential service quality or engagement issues).

Feature importance chart generated and viewable inline in the notebook's output cells.

## Files
- `churn_pipeline.ipynb` — complete notebook with all outputs saved inline: preprocessing, model training, GridSearchCV tuning, evaluation metrics, and the feature importance chart.

## Usage
The notebook exports the final pipeline with `joblib.dump()`. To reuse it after running the notebook:
```python
import joblib
pipeline = joblib.load("churn_pipeline.joblib")
predictions = pipeline.predict(raw_customer_dataframe)
probabilities = pipeline.predict_proba(raw_customer_dataframe)[:, 1]
```
