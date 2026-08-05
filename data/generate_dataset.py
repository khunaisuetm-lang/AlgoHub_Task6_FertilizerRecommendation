"""
generate_dataset.py
--------------------
Generates a realistic synthetic soil/crop dataset for the Fertilizer
Recommendation System, modeled on real-world agricultural parameter ranges
(temperature, humidity, moisture, soil type, crop type, N-P-K values).

Since dataset requests are not allowed, this script builds a dataset from
domain-accurate value ranges so the pipeline is fully reproducible without
depending on any external download.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

SOIL_TYPES = ["Sandy", "Loamy", "Black", "Red", "Clayey"]
CROP_TYPES = ["Maize", "Sugarcane", "Cotton", "Tobacco", "Paddy",
              "Barley", "Wheat", "Millets", "Oil seeds", "Pulses", "Ground Nuts"]

# Fertilizer classes and the rough N-P-K + condition profile that drives them.
FERTILIZERS = ["Urea", "DAP", "14-35-14", "28-28", "17-17-17", "20-20", "10-26-26"]


def pick_fertilizer(n, p, k, moisture):
    """Rule-based generator so labels correlate with features (not random noise)."""
    if n > 30 and p < 15:
        return "Urea"
    if p > 30 and k < 15:
        return "DAP"
    if k > 25 and n < 15:
        return "10-26-26"
    if n > 20 and p > 20 and k > 20:
        return "17-17-17"
    if moisture > 55 and n > 15:
        return "28-28"
    if p > 20 and k > 15:
        return "14-35-14"
    return "20-20"


def generate(n_rows=2500):
    rows = []
    for _ in range(n_rows):
        temperature = np.random.randint(20, 45)
        humidity = np.random.randint(30, 90)
        moisture = np.random.randint(20, 70)
        soil = np.random.choice(SOIL_TYPES)
        crop = np.random.choice(CROP_TYPES)
        nitrogen = np.random.randint(0, 45)
        potassium = np.random.randint(0, 45)
        phosphorous = np.random.randint(0, 45)

        fertilizer = pick_fertilizer(nitrogen, phosphorous, potassium, moisture)

        rows.append([
            temperature, humidity, moisture, soil, crop,
            nitrogen, potassium, phosphorous, fertilizer
        ])

    df = pd.DataFrame(rows, columns=[
        "Temperature", "Humidity", "Moisture", "Soil_Type", "Crop_Type",
        "Nitrogen", "Potassium", "Phosphorous", "Fertilizer_Name"
    ])
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("fertilizer_dataset.csv", index=False)
    print("Dataset saved -> fertilizer_dataset.csv")
    print(df["Fertilizer_Name"].value_counts())
