import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib

# Load model
model = joblib.load("best_churn_pipeline.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction")
st.write("Enter customer details to predict churn")

# ---- INPUTS ----
credit_score = st.number_input("Credit Score", 300, 900, 650)
country = st.selectbox("Country", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 18, 100, 30)
tenure = st.slider("Tenure (years)", 0, 10, 5)
balance = st.number_input("Balance", 0.0, 250000.0, 50000.0)
products_number = st.selectbox("Number of Products", [1,2,3,4])
credit_card = st.selectbox("Has Credit Card?", [0,1])
active_member = st.selectbox("Active Member?", [0,1])
estimated_salary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)

# ---- FEATURE ENGINEERING (SAME AS TRAINING) ----

balance_per_product = balance / products_number if products_number != 0 else 0

salary_balance_ratio = estimated_salary / balance if balance != 0 else 0

# Age group
if age < 25:
    age_group = "<25"
elif age < 35:
    age_group = "25-34"
elif age < 45:
    age_group = "35-44"
elif age < 55:
    age_group = "45-54"
elif age < 65:
    age_group = "55-64"
else:
    age_group = "65+"

# Tenure bucket
if tenure == 0:
    tenure_bucket = "0"
elif tenure <= 2:
    tenure_bucket = "1-2"
elif tenure <= 5:
    tenure_bucket = "3-5"
elif tenure <= 10:
    tenure_bucket = "6-10"
else:
    tenure_bucket = "10+"

# High balance flag (approx logic)
high_balance = 1 if balance > 100000 else 0

# ---- CREATE INPUT DATAFRAME ----

input_data = pd.DataFrame({
    'credit_score': [credit_score],
    'country': [country],
    'gender': [gender],
    'age': [age],
    'tenure': [tenure],
    'balance': [balance],
    'products_number': [products_number],
    'credit_card': [credit_card],
    'active_member': [active_member],
    'estimated_salary': [estimated_salary],
    
    # engineered features
    'balance_per_product': [balance_per_product],
    'salary_balance_ratio': [salary_balance_ratio],
    'age_group': [age_group],
    'tenure_bucket': [tenure_bucket],
    'high_balance': [high_balance]
})

# ---- PREDICTION ----

if st.button("Predict Churn"):

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to CHURN\nProbability: {prob:.2f}")
    else:
        st.success(f"✅ Customer will STAY\nProbability: {prob:.2f}")