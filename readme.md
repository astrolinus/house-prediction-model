# California Housing Price Prediction

A machine learning project that predicts median house values in California using a leak-free `scikit-learn` pipeline, comparing **Linear Regression**, **Decision Tree Regressor**, **Random Forest Regressor**, and **XGBoost Regressor**.

## Overview

This project uses the `housing.csv` dataset to predict California median home values. It splits the dataset before preprocessing to prevent data leakage, engineers domain-specific ratio features via a custom transformer, imputes missing values and scales/encodes features inside a `ColumnTransformer`, and evaluates all four regression models side by side.

[*] Download the California Housing Prices dataset by Cam Nugent at:
https://www.kaggle.com/datasets/camnugent/california-housing-prices

## Workflow

1. **Load & Split Data**: Reads `housing.csv`, separates features and target (`median_house_value`), and splits into 80% training and 20% testing sets (`random_state=404`) upfront to avoid data leakage.
2. **Feature Engineering (`HousingFeatureEngineer`)**: Custom `BaseEstimator`/`TransformerMixin` transformer that adds structural and density ratio features:
   - `rooms_per_household`: `total_rooms / households`
   - `bedrooms_per_room`: `total_bedrooms / total_rooms`
   - `people_per_household`: `population / households`
3. **Preprocessing (`ColumnTransformer`)**:
   - **Numeric features**: Median imputation (`SimpleImputer(strategy="median")`) followed by feature scaling (`StandardScaler`).
   - **Categorical feature (`ocean_proximity`)**: Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(drop="first", handle_unknown="ignore")`).
4. **Train Models**: Fits each regressor inside an end-to-end `Pipeline`:
   - `LinearRegression` (baseline)
   - `DecisionTreeRegressor` (`max_depth=10`, `min_samples_split=22`, `min_samples_leaf=10`, `random_state=42`)
   - `RandomForestRegressor` (`random_state=42`, `n_jobs=-1`)
   - `XGBRegressor` (`n_estimators=200`, `learning_rate=0.1`, `n_jobs=-1`, `random_state=404`)
5. **Evaluate**: Computes and compares MAE, RMSE, and R² scores on the test set.

## Requirements

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## How to Run

Run the script with:

```bash
python main.py
```

## Model Comparison & Results

```text
--- Linear Regression ---
Mean Absolute Error (MAE):      $49,955.58
Root Mean Squared Error (RMSE): $70,096.06
R-squared (R2) Score:           0.6350

--- Decision Tree Regressor ---
Mean Absolute Error (MAE):      $39,671.70
Root Mean Squared Error (RMSE): $58,868.95
R-squared (R2) Score:           0.7426

--- Random Forest Regressor ---
Mean Absolute Error (MAE):      $32,327.04
Root Mean Squared Error (RMSE): $49,390.31
R-squared (R2) Score:           0.8188

--- XGBoost Regressor ---
Mean Absolute Error (MAE):      $29,914.50
Root Mean Squared Error (RMSE): $46,127.21
R-squared (R2) Score:           0.8419
```

### Observations
Tree-based and gradient-boosted models capture non-linear spatial and structural patterns significantly better than the linear baseline, with **XGBoost Regressor** achieving the best overall performance:
- **Decision Tree Regressor**: Improved **R²** from **0.6350** to **0.7426**, reducing **RMSE** by **~$11,227** and **MAE** by **~$10,284** compared to Linear Regression.
- **Random Forest Regressor**: Improved **R²** to **0.8188**, lowering **RMSE** to **$49,390.31** and **MAE** to **$32,327.04**.
- **XGBoost Regressor**: Achieved the strongest accuracy with **R² = 0.8419**, lowering **RMSE** to **$46,127.21** (~$23,969 below Linear Regression and ~$3,263 below Random Forest) and **MAE** to **$29,914.50** (~$20,041 below Linear Regression).
