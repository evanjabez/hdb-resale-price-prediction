# HDB Resale Flat Price Prediction

Predicting Singapore HDB resale flat prices with gradient-boosted and random-forest regression models.

**Best model: HistGradientBoosting, R² = 0.962, MAE ≈ $26,600 on the test set** (36% lower error than Random Forest).

![Actual vs predicted resale price](images/actual_vs_predicted.png)

## Results

| Model | Test MAE | Test RMSE | Test R² | Holdout MAE (10 unseen rows) |
|---|---|---|---|---|
| **HistGradientBoosting** | **$26,577** | **$37,659** | **0.962** | **$20,537** |
| Random Forest | $41,754 | $58,949 | 0.907 | $37,733 |

The train and test R² scores are close (HGB: 0.971 vs 0.962), so the model generalises well rather than overfitting.

![Train vs test metrics](images/train_vs_test.png)

## Dataset

- **Source:** [Resale flat prices based on registration date from Jan-2017 onwards](https://data.gov.sg/datasets?query=resale+flat+prices), Housing & Development Board, via data.gov.sg
- **Size:** 235,588 transactions (Jan 2017 to Jul 2026). The models are trained on a random 50,000-row sample.
- **True holdout:** 10 rows set aside from *outside* the 50,000-row sample before any preprocessing or tuning, to check the models on genuinely unseen data.

## Approach

1. **Cleaning:** dropped `block` and `lease_commence_date`, and checked for missing values and IQR outliers.
2. **Feature engineering**
   - `storey_range` ("04 TO 06") converted to a numeric `storey_mid`
   - `remaining_lease` ("61 years 04 months") converted to decimal `remaining_lease_years`
   - `month` split into `sale_year` and `sale_month`
   - `street_name` (500+ values) frequency-encoded instead of one-hot encoded, to avoid exploding the column count
   - `town`, `flat_type` and `flat_model` one-hot encoded
3. **Split:** 80/20 train/test.
4. **Tuning:** `RandomizedSearchCV` with 3-fold cross-validation and 15 candidates per model, scored on MAE.
5. **Evaluation:** MAE, RMSE and R² on train and test, plus residual analysis, permutation feature importance and the true holdout check.

## Feature importance

Floor area, sale year, town and remaining lease drive price the most.

![Feature importance](images/feature_importance.png)

## How to run

```bash
pip install -r requirements.txt
```

1. Download the dataset CSV from data.gov.sg and save it as `data/Resaleflatprices.csv`.
2. Open `hdb_resale_price_prediction.ipynb` and run all cells.
3. The last cell asks for a flat's details and predicts its resale price.

## Tech

Python · pandas · NumPy · scikit-learn · SciPy · matplotlib · Jupyter

## Context

Group mini project for ET0737 Machine Learning & AI with Python, Diploma in Computer Engineering, Singapore Polytechnic (2026).
