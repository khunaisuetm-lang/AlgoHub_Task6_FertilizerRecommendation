"""
streamlit_app.py
-----------------
Streamlit frontend for the Fertilizer Recommendation System.
Run locally with:  streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Fertilizer Recommendation System",
    page_icon="🌱",
    layout="centered"
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    soil_encoder = joblib.load(os.path.join(MODEL_DIR, "soil_encoder.pkl"))
    crop_encoder = joblib.load(os.path.join(MODEL_DIR, "crop_encoder.pkl"))
    fert_encoder = joblib.load(os.path.join(MODEL_DIR, "fert_encoder.pkl"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
    best_model_name = joblib.load(os.path.join(MODEL_DIR, "best_model_name.pkl"))
    return model, soil_encoder, crop_encoder, fert_encoder, feature_cols, best_model_name


model, soil_encoder, crop_encoder, fert_encoder, feature_cols, best_model_name = load_artifacts()

st.title("🌱 Fertilizer Recommendation System")
st.caption(f"AlgoHub ML Internship — Week 6 Project  |  Model in use: **{best_model_name}**")
st.markdown("Enter your soil and crop conditions below to get an AI-powered fertilizer recommendation.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    temperature = st.slider("Temperature (°C)", 10, 50, 28)
    humidity = st.slider("Humidity (%)", 10, 100, 55)
    moisture = st.slider("Soil Moisture (%)", 10, 80, 40)
    soil_type = st.selectbox("Soil Type", soil_encoder.classes_)

with col2:
    crop_type = st.selectbox("Crop Type", crop_encoder.classes_)
    nitrogen = st.slider("Nitrogen (N)", 0, 50, 20)
    potassium = st.slider("Potassium (K)", 0, 50, 20)
    phosphorous = st.slider("Phosphorous (P)", 0, 50, 20)

st.divider()

if st.button("🔍 Recommend Fertilizer", use_container_width=True):
    input_df = pd.DataFrame([{
        "Temperature": temperature,
        "Humidity": humidity,
        "Moisture": moisture,
        "Soil_Type_enc": soil_encoder.transform([soil_type])[0],
        "Crop_Type_enc": crop_encoder.transform([crop_type])[0],
        "Nitrogen": nitrogen,
        "Potassium": potassium,
        "Phosphorous": phosphorous,
    }])[feature_cols]

    pred_enc = model.predict(input_df)[0]
    fertilizer = fert_encoder.inverse_transform([pred_enc])[0]

    st.success(f"### ✅ Recommended Fertilizer: **{fertilizer}**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({
            "Fertilizer": fert_encoder.classes_,
            "Confidence": probs
        }).sort_values("Confidence", ascending=False)
        st.bar_chart(prob_df.set_index("Fertilizer"))

st.divider()
with st.expander("ℹ️ About this project"):
    st.write("""
    This project is part of the **AlgoHub Software House ML Internship Program (Week 6)**.
    It recommends the most suitable fertilizer based on soil nutrients (N, P, K),
    environmental conditions (temperature, humidity, moisture), soil type, and crop type.

    **Models compared:** Random Forest, KNN, XGBoost — best model auto-selected by accuracy.
    **Backend:** FastAPI (see `/api`) for programmatic access.
    """)
