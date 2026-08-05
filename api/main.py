"""
main.py
--------
FastAPI backend for the Fertilizer Recommendation System.
Run locally with:  uvicorn main:app --reload
Docs available at: http://127.0.0.1:8000/docs
"""

import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

app = FastAPI(
    title="Fertilizer Recommendation API",
    description="AlgoHub ML Internship - Week 6 Project",
    version="1.0.0"
)

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
soil_encoder = joblib.load(os.path.join(MODEL_DIR, "soil_encoder.pkl"))
crop_encoder = joblib.load(os.path.join(MODEL_DIR, "crop_encoder.pkl"))
fert_encoder = joblib.load(os.path.join(MODEL_DIR, "fert_encoder.pkl"))
feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))


class FertilizerInput(BaseModel):
    temperature: float = Field(..., example=28)
    humidity: float = Field(..., example=55)
    moisture: float = Field(..., example=40)
    soil_type: str = Field(..., example="Loamy")
    crop_type: str = Field(..., example="Maize")
    nitrogen: float = Field(..., example=20)
    potassium: float = Field(..., example=20)
    phosphorous: float = Field(..., example=20)


@app.get("/")
def root():
    return {"message": "Fertilizer Recommendation API is running. Visit /docs for usage."}


@app.post("/predict")
def predict(data: FertilizerInput):
    input_df = pd.DataFrame([{
        "Temperature": data.temperature,
        "Humidity": data.humidity,
        "Moisture": data.moisture,
        "Soil_Type_enc": soil_encoder.transform([data.soil_type])[0],
        "Crop_Type_enc": crop_encoder.transform([data.crop_type])[0],
        "Nitrogen": data.nitrogen,
        "Potassium": data.potassium,
        "Phosphorous": data.phosphorous,
    }])[feature_cols]

    pred_enc = model.predict(input_df)[0]
    fertilizer = fert_encoder.inverse_transform([pred_enc])[0]

    return {
        "recommended_fertilizer": fertilizer,
        "input_received": data.dict()
    }
