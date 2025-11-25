import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load your dataset
df = pd.read_csv("ai4i2020.csv")

# Synthetic RUL based only on Tool wear
max_wear = df["Tool wear [min]"].max()
df["RUL"] = max_wear - df["Tool wear [min]"]

# RAW numeric features only
rul_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[rul_features]
y = df["RUL"]

# Train/validate split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
model.fit(X_train, y_train)

# Save model + feature list
joblib.dump(model, "rul_model.pkl")
joblib.dump(rul_features, "rul_feature_columns.pkl")

print("✔ RUL model saved successfully!")
print("✔ rul_feature_columns.pkl saved!")
