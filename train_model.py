
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Dataset
df = pd.read_csv("data/car_details_v3.csv")

print("Dataset Loaded Successfully!")
print("Original Dataset Shape:", df.shape)

# 2. Clean Column Names
df.columns = df.columns.str.strip().str.lower()

# 3. Remove Duplicate Records
df = df.drop_duplicates()

# 4. Extract Car Brand
if "name" in df.columns:
    df["brand"] = df["name"].astype(str).str.split().str[0]

# 5. Remove Unnecessary Columns
df = df.drop(
    columns=["id", "name", "torque"],
    errors="ignore"
)

# 6. Convert Numeric Features
numeric_columns = ["year", "km_driven", "mileage",
                   "engine", "max_power", "seats",
                   "selling_price"]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.extract(
                r"([-+]?\d*\.?\d+)"
            )[0],
            errors="coerce"
        )

# 7. Feature Engineering
df["car_age"] = 2026 - df["year"]

df = df.drop(columns=["year"], errors="ignore")

# 8. Remove Invalid Target Values
df = df.dropna(subset=["selling_price"])
df = df[df["selling_price"] > 0]

# 9. Separate Features and Target
X = df.drop(columns=["selling_price"])
y = df["selling_price"]

print("\nFeatures Used:")
print(X.columns.tolist())

# 10. Identify Column Types
categorical_cols = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

# 11. Preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# 12. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 13. Create Random Forest Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    ))
])

# 14. Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 15. Make Predictions
y_pred = model.predict(X_test)

# 16. Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 17. Actual vs Predicted Graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual Car Price")
plt.ylabel("Predicted Car Price")
plt.title("Actual vs Predicted Car Prices")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

print("\nGraph Saved Successfully!")

# 18. Save Model
joblib.dump(model, "car_price_model.pkl")

print("Trained Model Saved Successfully!")

# 19. Save Feature Information
joblib.dump(X.columns.tolist(), "model_features.pkl")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
