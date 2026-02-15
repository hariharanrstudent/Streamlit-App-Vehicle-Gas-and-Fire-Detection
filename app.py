import streamlit as st
import joblib
import numpy as np

st.title("Vehicle Gas and Fire Detection")

# Load model
model = joblib.load("decision_tree_model.joblib")

# Inputs
gas_avg = st.number_input("Gas Average")
temp_avg = st.number_input("Temperature Average")
dGas = st.number_input("Gas Difference")
dTemp = st.number_input("Temperature Difference")
flame = st.selectbox("Flame Detected?", [0, 1])

# Predict button
if st.button("Predict"):
    input_data = np.array([[gas_avg, temp_avg, dGas, dTemp, flame]])
    prediction = model.predict(input_data)
    st.success(f"Predicted Class: {prediction[0]}")
