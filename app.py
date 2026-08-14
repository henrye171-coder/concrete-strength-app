import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------
# Load the trained model and scaler (created in your notebook)
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("concrete_strength_model.pkl")
    scaler = joblib.load("concrete_scaler.pkl")
    return model, scaler

model, scaler = load_model_and_scaler()

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(page_title="Concrete Strength Predictor", page_icon="🧱")
st.title("🧱 Concrete Compressive Strength Predictor")
st.write(
    "Enter the mixture proportions and age below to predict the "
    "compressive strength (in MPa) of the resulting concrete."
)

st.divider()

# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    cement = st.number_input("Cement (kg/m³)", min_value=0.0, max_value=600.0, value=280.0, step=1.0)
    blast_furnace_slag = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, max_value=400.0, value=0.0, step=1.0)
    fly_ash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, max_value=250.0, value=0.0, step=1.0)
    water = st.number_input("Water (kg/m³)", min_value=100.0, max_value=250.0, value=185.0, step=1.0)

with col2:
    superplasticizer = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, max_value=35.0, value=6.0, step=0.5)
    coarse_aggregate = st.number_input("Coarse Aggregate (kg/m³)", min_value=750.0, max_value=1150.0, value=970.0, step=1.0)
    fine_aggregate = st.number_input("Fine Aggregate (kg/m³)", min_value=550.0, max_value=1000.0, value=775.0, step=1.0)
    age = st.number_input("Age (days)", min_value=1, max_value=365, value=28, step=1)

st.divider()

# ---------------------------------------------------------
# Predict
# ---------------------------------------------------------
if st.button("Predict Compressive Strength", type="primary"):

    # Guard against division by zero
    if cement == 0 or coarse_aggregate == 0:
        st.error("Cement and Coarse Aggregate must be greater than 0.")
    else:
        # Recreate the same engineered features used during training
        water_cement_ratio = water / cement
        total_binder = cement + blast_furnace_slag + fly_ash

        # Build the input row with the SAME column order used in training
        input_df = pd.DataFrame([{
            "cement": cement,
            "blast_furnace_slag": blast_furnace_slag,
            "fly_ash": fly_ash,
            "water": water,
            "superplasticizer": superplasticizer,
            "coarse_aggregate": coarse_aggregate,
            "fine_aggregate": fine_aggregate,
            "age": age,
            "water_cement_ratio": water_cement_ratio,
            "total_binder": total_binder,
        }])

        prediction = model.predict(input_df)[0]

        st.success(f"### Predicted Compressive Strength: **{prediction:.2f} MPa**")

        with st.expander("See derived features used in this prediction"):
            st.write(f"Water/Cement Ratio: **{water_cement_ratio:.3f}**")
            st.write(f"Total Binder (cement + slag + fly ash): **{total_binder:.1f} kg/m³**")

st.divider()
st.caption(
    "Model: Random Forest Regressor (tuned) — Test R² ≈ 0.92, MAE ≈ 3.4 MPa. "
    "Trained on the UCI Concrete Compressive Strength dataset."
)