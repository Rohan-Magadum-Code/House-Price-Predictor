import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("rf_model.pkl")

# Page config
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

# Title
st.title("🏠 House Price Prediction App")
st.caption("Predict house prices using Machine Learning")

st.divider()

# Input Section
st.subheader("📋 Enter House Details")

col1, col2 = st.columns(2)

with col1:
    grade = st.number_input("🏆 Grade of the house", 1, 13, 7)
    floors = st.number_input("🏢 Number of floors", 1, 3, 1)
    condition = st.number_input("🔧 Condition of the house", 1, 5, 3)
    bedrooms = st.number_input("🛏️ Number of bedrooms", 0, 10, 3)

with col2:
    bathrooms = st.number_input("🚿 Number of bathrooms", 0.0, 10.0, 2.0)
    living_area = st.number_input("📐 Living area (sq ft)", 100.0, 10000.0, 1500.0)
    schools_nearby = st.number_input("🏫 Schools nearby", 0, 10, 2)

st.divider()

# Prediction
st.subheader("🔮 Prediction")

X = np.array([[grade, floors, condition, bedrooms, bathrooms, living_area, schools_nearby]])

if st.button("🚀 Predict Price", use_container_width=True):
    predicted_price = model.predict(X)[0]

    st.success("✅ Prediction Successful!")

    st.metric(
        label="💰 Estimated House Price",
        value=f"${predicted_price:,.2f}"
    )

else:
    st.info("👆 Enter details and click *Predict Price* to see the result")