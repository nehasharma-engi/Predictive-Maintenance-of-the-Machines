import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("ai4i2020.csv", encoding="latin1")
# Synthetic RUL based on tool wear

# Use ONLY the 5 raw features (same as RUL)
failure_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[failure_features]
y = df["Machine failure"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train classifier
clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

clf.fit(X_train, y_train)

# Save model + columns
joblib.dump(clf, "failure_model.pkl")
joblib.dump(failure_features, "feature_columns.pkl")

print("✔ New failure model trained!")
print("✔ Saved failure_model.pkl")
print("✔ Saved feature_columns.pkl")
