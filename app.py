import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# -------------------------------------------------
# Load Your Trained XGBoost Model
# -------------------------------------------------
# Make sure you exported your model as model.pkl
xgb_model = pickle.load(open("model.pkl", "rb"))

# -------------------------------------------------
# Risk Graph Function
# -------------------------------------------------
def plot_risk_bar(risk):
    fig, ax = plt.subplots(figsize=(6, 3))
    color = "green" if risk < 35 else "orange" if risk < 65 else "red"

    ax.bar(["Health Risk"], [risk], color=color)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Risk Percentage")
    ax.set_title("Your Health Risk Level (%)", fontsize=14)

    ax.text(0, risk + 2, f"{risk:.2f}%", ha="center", fontsize=14)
    st.pyplot(fig)

# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.title("💙 AI Health Risk Prediction System")
st.write("Enter your medical details below to get your health risk percentage.")

# -------------------------------------------------
# User Input Form
# -------------------------------------------------
with st.form("health_form"):

    st.subheader("📝 Personal Information")
    age = st.number_input("Age", min_value=1, max_value=120, value=30)
    sex = st.selectbox("Sex", [0, 1])  # 0 = Female, 1 = Male

    st.subheader("🩺 Diabetes-Related Features")
    pregnancies = st.number_input("Pregnancies", 0, 20, 0)
    glucose = st.number_input("Glucose Level", 0, 300, 100)
    blood_pressure = st.number_input("Blood Pressure", 0, 200, 80)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin Level", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 5.0, 0.5)

    st.subheader("❤️ Heart-Related Features")
    cp = st.number_input("Chest Pain Type (0–3)", 0, 3, 0)
    resting_bp = st.number_input("Resting BP", 0, 200, 120)
    cholesterol = st.number_input("Cholesterol", 0, 600, 200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    rest_ecg = st.selectbox("Rest ECG", [0, 1])
    max_hr = st.number_input("Max Heart Rate", 0, 250, 150)
    exercise_angina = st.selectbox("Exercise-Induced Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak (ST Depression)", 0.0, 10.0, 1.0)
    slope = st.number_input("Slope (0–2)", 0, 2, 1)
    ca = st.number_input("Major Vessels (0–4)", 0, 4, 0)
    thal = st.number_input("Thal (0–3)", 0, 3, 1)

    submitted = st.form_submit_button("🔍 Predict Health Risk")

# -------------------------------------------------
# When User Clicks Submit
# -------------------------------------------------
if submitted:
    # Create input array
    user_input = np.array([[
        age, sex, pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, dpf, cp, resting_bp, cholesterol, fasting_bs,
        rest_ecg, max_hr, exercise_angina, oldpeak, slope, ca, thal
    ]])

    # Predict risk
    risk = xgb_model.predict(user_input)[0]

    st.success(f"### ✅ Predicted Health Risk: **{risk:.2f}%**")
    plot_risk_bar(risk)
