import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings("ignore")

model = joblib.load('final_stacking_model.pkl')

st.set_page_config(page_title="Exam Score Predictor", layout="centered")

st.title("Student Exam Performance Prediction")

study_hours = st.slider("Study Hours per Day", 0.0, 12.0, 2.0)
attendance = st.slider("Attendance (%)", 0.0, 100.0, 80.0)
mental_health = st.slider("Mental Health Rating (1–10)", 1, 10, 5)
sleep_hours = st.slider("Sleep Hours per Night", 0.0, 12.0, 7.0)
social_media = st.slider("Social Media Hours", 0.0, 10.0, 2.0)
netflix = st.slider("Netflix Hours", 0.0, 10.0, 1.5)

part_time_job = st.selectbox("Part-time Job", ["No", "Yes"])
gender = st.selectbox("Gender", ["Male", "Female"])
diet_quality = st.selectbox("Diet Quality", ["Poor", "Average", "Good"])
parental_education = st.selectbox("Parental Education Level", ["High School", "Bachelor", "Master"])
internet_quality = st.selectbox("Internet Quality", ["Poor", "Average", "Good"])
extracurricular = st.selectbox("Extracurricular Participation", ["No", "Yes"])

age = st.slider("Age", 15, 30, 20)
exercise = st.slider("Exercise Frequency (per week)", 0, 7, 3)

if st.button("Predict Exam Score"):
    df_input = pd.DataFrame([{
        'study_hours_per_day': study_hours,
        'attendance_percentage': attendance,
        'mental_health_rating': mental_health,
        'sleep_hours': sleep_hours,
        'social_media_hours': social_media,
        'netflix_hours': netflix,
        'part_time_job': 1 if part_time_job == "Yes" else 0,
        'gender': 1 if gender == "Male" else 0,
        'diet_quality': {"Poor": 0, "Average": 1, "Good": 2}[diet_quality],
        'parental_education_level': {"High School": 0, "Bachelor": 1, "Master": 2}[parental_education],
        'internet_quality': {"Poor": 0, "Average": 1, "Good": 2}[internet_quality],
        'extracurricular_participation': 1 if extracurricular == "Yes" else 0,
        'age': age,
        'exercise_frequency': exercise
    }])

    df_input['efficient_study'] = df_input['study_hours_per_day'] * (df_input['attendance_percentage'] / 100)
    df_input['wellness_score'] = df_input['sleep_hours'] * df_input['mental_health_rating']
    df_input['screen_time'] = df_input['social_media_hours'] + df_input['netflix_hours']
    df_input['dedication'] = df_input['study_hours_per_day'] / (df_input['screen_time'] + 1)

    prediction = model.predict(df_input)[0]
    prediction = np.clip(prediction, 0, 100)

    st.success(f"Predicted Exam Score: {prediction:.2f}")