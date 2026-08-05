"""
train_models.py
----------------
Trains and compares three classification models for Fertilizer Recommendation:
  1. Random Forest
  2. K-Nearest Neighbors (KNN)
  3. XGBoost

The best-performing model (by accuracy) is saved along with the label/feature
encoders for use in the Streamlit app and FastAPI backend.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

DATA_PATH = "../data/fertilizer_dataset.csv"
MODEL_DIR = "."


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def preprocess(df):
    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    fert_encoder = LabelEncoder()

    df["Soil_Type_enc"] = soil_encoder.fit_transform(df["Soil_Type"])
    df["Crop_Type_enc"] = crop_encoder.fit_transform(df["Crop_Type"])
    df["Fertilizer_enc"] = fert_encoder.fit_transform(df["Fertilizer_Name"])

    feature_cols = [
        "Temperature", "Humidity", "Moisture", "Soil_Type_enc",
        "Crop_Type_enc", "Nitrogen", "Potassium", "Phosphorous"
    ]

    X = df[feature_cols]
    y = df["Fertilizer_enc"]

    return X, y, soil_encoder, crop_encoder, fert_encoder, feature_cols


def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        trained_models[name] = model
        print(f"\n{'='*50}\nModel: {name}  |  Accuracy: {acc:.4f}\n{'='*50}")
        print(classification_report(y_test, preds, zero_division=0))

    return results, trained_models


def main():
    df = load_data()
    X, y, soil_encoder, crop_encoder, fert_encoder, feature_cols = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results, trained_models = train_and_evaluate(X_train, X_test, y_train, y_test)

    best_name = max(results, key=results.get)
    best_model = trained_models[best_name]
    print(f"\nBest Model: {best_name} (Accuracy: {results[best_name]:.4f})")

    joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
    joblib.dump(soil_encoder, f"{MODEL_DIR}/soil_encoder.pkl")
    joblib.dump(crop_encoder, f"{MODEL_DIR}/crop_encoder.pkl")
    joblib.dump(fert_encoder, f"{MODEL_DIR}/fert_encoder.pkl")
    joblib.dump(feature_cols, f"{MODEL_DIR}/feature_cols.pkl")
    joblib.dump(best_name, f"{MODEL_DIR}/best_model_name.pkl")

    with open(f"{MODEL_DIR}/model_comparison.txt", "w") as f:
        f.write("Model Comparison - Fertilizer Recommendation System\n")
        f.write("="*50 + "\n")
        for name, acc in results.items():
            f.write(f"{name}: {acc:.4f}\n")
        f.write(f"\nBest Model Selected: {best_name}\n")

    print("\nAll models, encoders, and comparison report saved successfully.")


if __name__ == "__main__":
    main()
