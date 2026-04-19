import streamlit as st
import pandas as pd
from model import train_model

st.title("🏎️ F1 Race Position Predictor (Advanced)")

# Load datasets (for dropdowns)
drivers = pd.read_csv("drivers.csv")
circuits = pd.read_csv("circuits.csv")

# Extract names
driver_list = drivers["driverRef"].dropna().unique()
circuit_list = circuits["name"].dropna().unique()

# Train model
model, columns = train_model()

# Inputs
grid = st.number_input("Grid Position", 1, 20, 5)
year = st.number_input("Year", 2000, 2024, 2023)

# 🔥 Dropdowns
driver = st.selectbox("Select Driver", sorted(driver_list))
circuit = st.selectbox("Select Circuit", sorted(circuit_list))

if st.button("Predict"):

    # Create input dataframe
    input_data = pd.DataFrame(columns=columns)
    input_data.loc[0] = 0

    # Fill numeric values
    input_data["grid"] = grid
    input_data["year"] = year
    input_data["driver_circuit_avg"] = 5  # default

    # Encode driver
    driver_col = f"driver_{driver}"
    if driver_col in input_data.columns:
        input_data[driver_col] = 1

    # Encode circuit
    circuit_col = f"circuit_{circuit}"
    if circuit_col in input_data.columns:
        input_data[circuit_col] = 1

    # Predict
    prediction = model.predict(input_data)

    st.success(f"🏁 Predicted Finishing Position: {int(prediction[0])}")