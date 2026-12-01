import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the dataset and split first so preprocessing doesn't leak test data
df = pd.read_csv("housing.csv")
X = df.drop(columns=["median_house_value"])
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=404
)

# Add derived room and household ratio features inside the pipeline
class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
        X["people_per_household"] = X["population"] / X["households"]
        return X

# Group numeric and categorical features (including the engineered ones)
num_cols = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "people_per_household"
]
cat_cols = ["ocean_proximity"]

# Impute missing values, scale numerics, and one-hot encode categories
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# Models to compare
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree Regressor": DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=22,
        min_samples_leaf=10,
        random_state=42
    ),
    "Random Forest Regressor": RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ),
    "XGBoost Regressor": XGBRegressor(
        n_estimators=200,
        n_jobs=-1,
        learning_rate=0.1,
        random_state=404
    )
}

# Print and return MAE, RMSE, and R2 for a model
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"--- {model_name} ---")
    print(f"Mean Absolute Error (MAE):      ${mae:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"R-squared (R2) Score:           {r2:.4f}\n")
    return mae, rmse, r2

# Train and evaluate each model end-to-end
results = {}

for name, regressor in models.items():
    full_pipeline = Pipeline([
        ("feature_engineering", HousingFeatureEngineer()),
        ("preprocessing", preprocessor),
        ("model", regressor)
    ])
    
    full_pipeline.fit(X_train, y_train)
    y_pred = full_pipeline.predict(X_test)
    results[name] = evaluate_model(y_test, y_pred, name)