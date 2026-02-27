import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Drug Recommendation System",
    page_icon="💊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
svc = pickle.load(open("svc.pkl", "rb"))

# ---------------- LOAD DATA ----------------
description = pd.read_csv("description.csv")
precautions = pd.read_csv("precautions_df.csv")
medications = pd.read_csv("medications.csv")
diets = pd.read_csv("diets.csv")
workout = pd.read_csv("workout_df.csv")

# ---------------- SYMPTOMS & DISEASE MAP ----------------
symptoms_dict = {
    'itching': 0, 'skin_rash': 1, 'nodal_skin_eruptions': 2,
    'continuous_sneezing': 3, 'shivering': 4, 'chills': 5,
    'joint_pain': 6, 'stomach_pain': 7, 'acidity': 8,
    'vomiting': 11, 'fatigue': 14, 'weight_loss': 19,
    'cough': 24, 'high_fever': 25, 'headache': 31,
    'nausea': 34, 'loss_of_appetite': 35,
    'back_pain': 37, 'diarrhoea': 40,
    'yellowing_of_eyes': 43, 'chest_pain': 56,
    'dizziness': 64, 'muscle_pain': 97,
    'depression': 95
}

diseases_list = {
    0: 'Vertigo',
    1: 'AIDS',
    2: 'Acne',
    3: 'Alcoholic hepatitis',
    4: 'Allergy',
    5: 'Arthritis',
    6: 'Bronchial Asthma',
    7: 'Cervical spondylosis',
    8: 'Chicken pox',
    9: 'Chronic cholestasis',
    10: 'Common Cold',
    11: 'Dengue',
    12: 'Diabetes',
    13: 'Hemorrhoids',
    14: 'Drug Reaction',
    15: 'Fungal infection',
    16: 'GERD',
    17: 'Gastroenteritis',
    18: 'Heart attack',
    19: 'Hepatitis B',
    20: 'Hepatitis C',
    21: 'Hepatitis D',
    22: 'Hepatitis E',



    
    23: 'Hypertension',
    24: 'Hyperthyroidism',
    25: 'Hypoglycemia',
    26: 'Hypothyroidism',
    27: 'Impetigo',
    28: 'Jaundice',
    29: 'Malaria',
    30: 'Migraine',
    31: 'Osteoarthritis',
    32: 'Paralysis',
    33: 'Peptic ulcer',
    34: 'Pneumonia',
    35: 'Psoriasis',
    36: 'Tuberculosis',
    37: 'Typhoid',
    38: 'Urinary tract infection',
    39: 'Varicose veins',
    40: 'Hepatitis A'
}

# ---------------- FUNCTIONS ----------------
def predict_disease(symptoms):
    input_vector = [0] * 132
    all_symptoms = [
    'itching', 'skin_rash', 'nodal_skin_eruptions',
    ...
] 
    all_symptoms = [...]  # length = 132
 # length = 132

    for symptom in symptoms:
        input_vector[symptoms_dict[symptom]] = 1
    return diseases_list[svc.predict([input_vector])[0]]

def get_details(disease):
    desc = description[description['Disease'] == disease]['Description'].values
    pre = precautions[precautions['Disease'] == disease].values
    med = medications[medications['Disease'] == disease]['Medication'].values
    die = diets[diets['Disease'] == disease]['Diet'].values
    wrk = workout[workout['disease'] == disease]['workout'].values
    return desc, pre, med, die, wrk

# ---------------- UI ----------------
st.title("💊 Drug Recommendation System")
st.markdown("Predict diseases and get medication, diet & workout suggestions")

st.sidebar.header("🧾 Enter Symptoms")
selected_symptoms = st.sidebar.multiselect(
    "Select your symptoms:",
    sorted(symptoms_dict.keys())
)

if st.sidebar.button("🔍 Predict Disease"):
    if len(selected_symptoms) == 0:
        st.warning("Please select at least one symptom")
    else:
        disease = predict_disease(selected_symptoms)
        desc, pre, med, die, wrk = get_details(disease)

        st.success(f"🦠 Predicted Disease: *{disease}*")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📖 Description")
            st.write(desc[0] if len(desc) else "No description available")

            st.subheader("💊 Medications")
            for m in med:
                st.write("•", m)

        with col2:
            st.subheader("⚠ Precautions")
            if len(pre):
                for i in range(1, 5):
                    st.write(f"{i}. {pre[0][i]}")

            st.subheader("🥗 Diet")
            for d in die:
                st.write("•", d)

            st.subheader("🏃 Workout")
            for w in wrk:
                st.write("•", w)

st.markdown("---")
st.caption("⚕ This system is for educational purposes only. Consult a doctor.")







