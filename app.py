import streamlit as st
import pickle
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Load Model & Scaler

if not os.path.exists('best_model.pkl') or not os.path.exists('scaler.pkl'):
    st.error("Model files not found. Please make sure best_model.pkl and scaler.pkl are in the same folder.")
    st.stop()

    
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# App Header
st.title("❤️ Heart Disease Prediction App")

# Input Form
st.subheader("Enter Patient Details")

# Input Fields

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=50
)

gender = st.selectbox(
    "Gender",
    [0, 1],
    format_func=lambda x: "Female" if x == 0 else "Male"
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    [0, 1, 2, 3]
)

resting_bp = st.number_input(
    "Resting Blood Pressure",
    min_value=50,
    max_value=250,
    value=120
)

cholesterol = st.number_input(
    "Cholesterol",
    min_value=50,
    max_value=600,
    value=200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    [0, 1]
)

rest_ecg = st.selectbox(
    "Rest ECG",
    [0, 1, 2]
)

max_heart_rate = st.number_input(
    "Maximum Heart Rate",
    min_value=50,
    max_value=250,
    value=150
)

exercise_angina = st.selectbox(
    "Exercise Angina",
    [0, 1]
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=0.0,
    max_value=10.0,
    value=1.0,
    format="%.1f"
)

slope = st.selectbox( 
    "Slope", [0, 1, 2] )

major_vessels = st.selectbox(
    "Major Vessels",
    [0, 1, 2, 3]
)

thalassemia = st.selectbox(
    "Thalassemia",
    [0, 1, 2, 3]
)

# Predict Button

if st.button("Predict"):

    # Feature Engineering
    age_restingbp = age * resting_bp

    cholesterol_heartrate = (
        cholesterol / (max_heart_rate + 1)
    )

    oldpeak_age = oldpeak * age

    # Create Feature Array
    features = np.array([[
        age,
        gender,
        chest_pain,
        resting_bp,
        cholesterol,
        fasting_bs,
        rest_ecg,
        max_heart_rate,
        exercise_angina,
        oldpeak,
        slope,
        major_vessels,
        thalassemia,
        age_restingbp,
        cholesterol_heartrate,
        oldpeak_age
    ]])

    # Scaling
    features_scaled = scaler.transform(features)

    # Prediction
    prediction = model.predict(features_scaled)[0]

    # Probability
    probability = model.predict_proba(features_scaled)[0]

       # Result
    
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            f"High Risk — Heart Disease Detected ({probability[1]*100:.1f}%)"
        )
    else:
        st.success(
            f"Low Risk — No Heart Disease Detected ({probability[0]*100:.1f}%)"
        )
