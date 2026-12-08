import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Prédiction de sortie patient", page_icon="🏥", layout="wide")
st.title("🏥 Prédiction : domicile ou autre destination")

# --- Statut de l'API ---
try:
    ok = requests.get(f"{API_URL}/health", timeout=3).ok
    st.sidebar.success("API connectée" if ok else "API en erreur")
except requests.exceptions.RequestException:
    st.sidebar.error("API injoignable (lance uvicorn)")

AGES = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
        "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
MED_LEVELS = ["No", "Steady", "Up", "Down"]

with st.form("patient_form"):
    st.subheader("Patient")
    c1, c2, c3 = st.columns(3)
    with c1:
        race = st.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"])
        gender = st.selectbox("Genre", ["Female", "Male"])
        age = st.selectbox("Âge", AGES, index=7)
    with c2:
        admission_type_id = st.number_input("Admission type ID", 1, 8, 1)
        admission_source_id = st.number_input("Admission source ID", 1, 26, 7)
        medical_specialty = st.text_input("Spécialité médicale", "InternalMedicine")
    with c3:
        time_in_hospital = st.number_input("Jours à l'hôpital", 1, 14, 5)
        num_lab_procedures = st.number_input("Nb analyses", 0, 150, 45)
        num_procedures = st.number_input("Nb procédures", 0, 10, 1)

    st.subheader("Historique et diagnostics")
    c4, c5, c6 = st.columns(3)
    with c4:
        num_medications = st.number_input("Nb médicaments", 0, 100, 15)
        number_diagnoses = st.number_input("Nb diagnostics", 1, 20, 8)
    with c5:
        number_emergency = st.number_input("Nb urgences", 0, 50, 0)
        number_inpatient = st.number_input("Nb hospitalisations", 0, 50, 1)
        number_outpatient = st.number_input("Nb consultations externes", 0, 50, 0)
    with c6:
        diag_1 = st.text_input("Diagnostic 1", "428")
        diag_2 = st.text_input("Diagnostic 2", "250.01")
        diag_3 = st.text_input("Diagnostic 3", "401")

    st.subheader("Biologie et traitement")
    c7, c8, c9 = st.columns(3)
    with c7:
        A1Cresult = st.selectbox("A1C", ["None", ">7", ">8", "Norm"], index=2)
        max_glu_serum = st.selectbox("Glucose sérique max", ["None", ">200", ">300", "Norm"])
    with c8:
        change = st.selectbox("Changement de traitement", ["Ch", "No"])
        diabetesMed = st.selectbox("Médicament antidiabétique", ["Yes", "No"])
    with c9:
        insulin = st.selectbox("Insuline", MED_LEVELS, index=2)
        metformin = st.selectbox("Metformine", MED_LEVELS, index=1)

    submitted = st.form_submit_button("Prédire", type="primary")

if submitted:
    payload = {
        "A1Cresult": A1Cresult,
        "admission_source_id": admission_source_id,
        "admission_type_id": admission_type_id,
        "age": age,
        "change": change,
        "diabetesMed": diabetesMed,
        "diag_1": diag_1,
        "diag_2": diag_2,
        "diag_3": diag_3,
        "gender": gender,
        "max_glu_serum": max_glu_serum,
        "medical_specialty": medical_specialty,
        "medications": {"insulin": insulin, "metformin": metformin},
        "num_lab_procedures": num_lab_procedures,
        "num_medications": num_medications,
        "num_procedures": num_procedures,
        "number_diagnoses": number_diagnoses,
        "number_emergency": number_emergency,
        "number_inpatient": number_inpatient,
        "number_outpatient": number_outpatient,
        "race": race,
        "time_in_hospital": time_in_hospital,
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if r.status_code == 200:
            res = r.json()
            proba = res["proba_domicile"]
            if res["prediction"] == "Autre destination":
                st.warning(f"Prédiction : **{res['prediction']}**")
            else:
                st.success(f"Prédiction : **{res['prediction']}**")
            st.metric("Probabilité « domicile »", f"{proba:.1%}",
                      help=f"Seuil de décision : {res['threshold']}")
            st.progress(min(max(proba, 0.0), 1.0))
            with st.expander("Réponse brute / payload envoyé"):
                st.json(res)
                st.json(payload)
        else:
            st.error(f"Erreur {r.status_code}")
            st.json(r.json())
    except requests.exceptions.RequestException as e:
        st.error(f"Impossible de joindre l'API : {e}")
