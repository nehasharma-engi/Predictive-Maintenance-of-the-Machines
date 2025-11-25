# ============================================================
# STREAMLIT DASHBOARD — Predictive Maintenance (AI4I Dataset)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# ==============================
# Page Setup
# ==============================
st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")
st.title("🔧 Predictive Maintenance Dashboard")
st.write("Real-time machine health monitoring using AI4I 2020 dataset.")


# ==============================
# Load Models
# ==============================
@st.cache_resource
def load_models():
    clf = joblib.load("failure_model.pkl")              # Failure model
    rfr = joblib.load("rul_model.pkl")                  # RUL model (your retrained version)
    failure_cols = joblib.load("feature_columns.pkl")   # failure model feature list
    rul_cols = joblib.load("rul_feature_columns.pkl")   # RUL model feature list (5 raw features)
    return clf, rfr, failure_cols, rul_cols


clf, rfr, failure_cols, rul_cols = load_models()


# ==============================
# Sidebar Inputs
# ==============================
st.sidebar.header("Machine Sensor Input")

input_data = {}

# Show only RUL columns in sidebar (the 5 raw features)
for col in rul_cols:
    input_data[col] = st.sidebar.number_input(col, value=0.0, step=0.1)

st.sidebar.write("⚠ All other engineered features are auto-filled as 0.")


# ==============================
# Convert Input to DataFrame
# ==============================
def make_input_df(cols):
    df = pd.DataFrame([input_data])
    for col in cols:
        if col not in df.columns:
            df[col] = 0.0
    return df[cols]


# Prepare datasets for both models
input_df_failure = make_input_df(failure_cols)
input_df_rul = make_input_df(rul_cols)


# ==============================
# Predictions
# ==============================
failure_prob = clf.predict_proba(input_df_failure)[0][1]
rul_pred = rfr.predict(input_df_rul)[0]


# ==============================
# Dashboard Layout
# ==============================
col1, col2 = st.columns(2)

# FAILURE PANEL
with col1:
    st.subheader("⚠ Failure Probability")
    st.metric("Probability", f"{failure_prob * 100:.2f} %")

    if failure_prob > 0.6:
        st.error("🚨 HIGH RISK — Maintenance Required")
    elif failure_prob > 0.3:
        st.warning("⚠ Moderate Risk — Monitor Machine")
    else:
        st.success("✔ Machine Healthy")

# RUL PANEL
with col2:
    st.subheader("⏳ Estimated Remaining Useful Life (RUL)")
    st.metric("Hours", f"{rul_pred:.1f}")

    if rul_pred < 50:
        st.error("🔴 Very Low RUL — Replace Soon")
    elif rul_pred < 150:
        st.warning("🟡 Medium RUL — Schedule Maintenance")
    else:
        st.success("🟢 Healthy RUL")


# ==============================
# Batch CSV Prediction
# ==============================
st.subheader("📤 Upload CSV for Batch Prediction")
uploaded = st.file_uploader("Upload CSV with same columns as training dataset")

if uploaded:
    df_up = pd.read_csv(uploaded)
    st.write("Preview:", df_up.head())

    # Fill missing columns
    for col in failure_cols:
        if col not in df_up.columns:
            df_up[col] = 0.0

    df_up["Failure Probability"] = clf.predict_proba(df_up[failure_cols])[:, 1]
    df_up["Predicted RUL"] = rfr.predict(df_up[rul_cols])

    st.write("Predictions:", df_up.head())

    st.download_button(
        "Download Predictions CSV",
        df_up.to_csv(index=False),
        file_name="maintenance_predictions.csv",
        mime="text/csv"
    )


# ==============================
# Feature Importance
# ==============================
st.subheader("📊 Feature Importance (Failure Model)")

importances = clf.feature_importances_
idx = np.argsort(importances)[-10:]

plt.figure(figsize=(10, 5))
plt.barh(np.array(failure_cols)[idx], importances[idx])
plt.title("Top 10 Important Features for Failure Prediction")
plt.xlabel("Importance Score")
st.pyplot(plt)
plt.clf()  # Clear figure for future plots