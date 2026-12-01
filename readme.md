# California Housing Price Prediction

A machine learning project that predicts median house values in California using a leak-free `scikit-learn` pipeline, comparing **Linear Regression**, **Decision Tree Regressor**, **Random Forest Regressor**, and **XGBoost Regressor**.

## Overview

This project uses the `housing.csv` dataset to predict California median home values. It splits the dataset before preprocessing to prevent data leakage, engineers domain-specific ratio features via a custom transformer, imputes missing values and scales/encodes features inside a `ColumnTransformer`, and evaluates all four regression models side by side.

[*] Download the California Housing Prices dataset by Cam Nugent at:
https://www.kaggle.com/datasets/camnugent/california-housing-prices

### Interactive Jupyter Lab Experimentation
To facilitate hands-on experimentation with models, datasets, and feature engineering methods, this project includes an interactive Jupyter notebook: **`main_lab.ipynb`**.

Using the Jupyter Lab / Notebook interface, you can:
- **Experiment with Data & Preprocessing**: Inspect intermediate data shapes, test alternate missing value imputations, or try new categorical encodings.
- **Test Feature Engineering Methods**: Create and evaluate new ratio or geographical features on the fly.
- **Tune & Benchmark Models**: Interactively test different algorithms (e.g. Linear Models, Random Forest, XGBoost) and tune hyperparameters like `max_depth`, `n_estimators`, or `min_samples_split` cell-by-cell.

## Project Structure

- `main.py`: Complete Python script training and evaluating Linear Regression, Decision Tree, Random Forest, and XGBoost models.
- `main_lab.ipynb`: Interactive Jupyter Lab / Notebook environment for step-by-step experimentation with data, features, and modeling methods.
- `housing.csv`: California housing dataset.
- `requirements.txt`: Python package dependencies.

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

### Option 1: Run the Standalone Script
Run the complete automated pipeline from the terminal:

```bash
python main.py
```

### Option 2: Interactive Experimentation with Jupyter Lab / Notebook
Launch Jupyter Lab or Notebook to run and experiment interactively cell-by-cell:

```bash
jupyter lab
# or
jupyter notebook main_lab.ipynb
```
*You can also open `main_lab.ipynb` directly in VS Code.*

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
