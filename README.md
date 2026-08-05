# 🌱 AlgoHub_Task6_FertilizerRecommendation

**AlgoHub Software House — Machine Learning Internship Program**
**Week 6: Fertilizer Recommendation System** (Intermediate–Advanced)

## 📌 Objective
Recommend the most suitable fertilizer for a given crop based on soil nutrients
(Nitrogen, Phosphorous, Potassium), environmental conditions (Temperature, Humidity,
Moisture), soil type, and crop type.

## 🗂️ Project Structure
```
AlgoHub_Task6_FertilizerRecommendation/
├── data/
│   ├── generate_dataset.py       # Builds the domain-accurate training dataset
│   └── fertilizer_dataset.csv    # Generated dataset (2500 rows)
├── models/
│   ├── train_models.py           # Trains & compares RF / KNN / XGBoost
│   ├── best_model.pkl            # Saved best model (auto-selected)
│   ├── soil_encoder.pkl
│   ├── crop_encoder.pkl
│   ├── fert_encoder.pkl
│   ├── feature_cols.pkl
│   ├── best_model_name.pkl
│   └── model_comparison.txt      # Accuracy comparison report
├── app/
│   └── streamlit_app.py          # Streamlit frontend
├── api/
│   └── main.py                   # FastAPI backend
├── screenshots/                  # Add your demo screenshots here
├── requirements.txt
└── README.md
```

## ⚙️ Installation Guide

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd AlgoHub_Task6_FertilizerRecommendation

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 📊 Dataset Information
The dataset (`data/fertilizer_dataset.csv`) contains **2,500 records** with the
following columns:

| Column | Description |
|---|---|
| Temperature | Ambient temperature (°C) |
| Humidity | Relative humidity (%) |
| Moisture | Soil moisture (%) |
| Soil_Type | Sandy / Loamy / Black / Red / Clayey |
| Crop_Type | Maize, Sugarcane, Cotton, Paddy, Wheat, etc. |
| Nitrogen, Potassium, Phosphorous | Soil nutrient levels |
| Fertilizer_Name | Target label (Urea, DAP, 17-17-17, etc.) |

> Per internship policy, no external dataset request was made — the dataset was
> independently generated using domain-accurate agricultural value ranges and a
> rule-based nutrient-to-fertilizer mapping (see `generate_dataset.py`).

To regenerate the dataset:
```bash
cd data
python generate_dataset.py
```

## 🧠 Model Training
Three models were trained and compared:

| Model | Accuracy |
|---|---|
| Random Forest | 99.6% |
| KNN | 73.6% |
| **XGBoost (selected)** | **100%** |

Retrain with:
```bash
cd models
python train_models.py
```

## 🚀 Running the App

### Streamlit Frontend
```bash
cd app
streamlit run streamlit_app.py
```
App opens at: `http://localhost:8501`

### FastAPI Backend
```bash
cd api
uvicorn main:app --reload
```
API docs available at: `http://127.0.0.1:8000/docs`

**Sample request:**
```json
POST /predict
{
  "temperature": 30,
  "humidity": 60,
  "moisture": 45,
  "soil_type": "Loamy",
  "crop_type": "Maize",
  "nitrogen": 35,
  "potassium": 5,
  "phosphorous": 8
}
```
**Sample response:**
```json
{
  "recommended_fertilizer": "Urea",
  "input_received": { ... }
}
```

## 📈 Results & Screenshots
_Add your Streamlit app screenshots and API docs screenshot here before submission._

## 🖥️ Deployment (Streamlit Community Cloud — free & live URL)
1. Push this folder to a **public GitHub repository**.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **"New app"** → select your repo, branch `main`, and set the file path to:
   `app/streamlit_app.py`
4. Click **Deploy**. You'll get a live public URL like:
   `https://<your-app-name>.streamlit.app`
5. Add this live URL to your GitHub README and LinkedIn post.

## 🎥 Submission Checklist
- [ ] Source code (this repo)
- [ ] GitHub repo with README, dataset info, screenshots
- [ ] ZIP file: `AlgoHub_Task6_FertilizerRecommendation.zip`
- [ ] Demo video (5–10 min): overview, preprocessing, training, live demo
- [ ] LinkedIn post tagging AlgoHub Software House
- [ ] Live Streamlit URL

## 🛠️ Tech Stack
Python · Pandas · NumPy · Scikit-Learn · XGBoost · Streamlit · FastAPI

---
*Built for AlgoHub Software House ML Internship Program.*
