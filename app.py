from pathlib import Path
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/churn_model.pkl")

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")
st.title("Customer Churn Prediction Dashboard")

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python generate_data.py` and `python train.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Enter Customer Details")
tenure = st.slider("Tenure in months", 1, 72, 12)
monthly_charges = st.slider("Monthly charges", 20.0, 130.0, 75.0)
support_calls = st.slider("Support calls", 0, 10, 2)
contract_type = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
payment_delay_days = st.slider("Payment delay days", 0, 20, 3)
usage_hours = st.slider("Monthly usage hours", 1.0, 100.0, 45.0)

row = pd.DataFrame([{ 
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "contract_type": contract_type,
    "payment_delay_days": payment_delay_days,
    "usage_hours": usage_hours,
}])

if st.button("Predict Churn Risk"):
    probability = model.predict_proba(row)[0, 1]
    prediction = "High Risk" if probability >= 0.5 else "Low Risk"
    st.metric("Churn Probability", f"{probability * 100:.2f}%")
    st.success(f"Prediction: {prediction}")
