from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

import pandas as pd
import numpy as np
import joblib
import torch

from pytorch_tabnet.tab_model import TabNetClassifier

# ------------------ App Setup ------------------
app = FastAPI(title="Heart Disease Predictor")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ------------------ Load Model ------------------
scaler = joblib.load("models/scaler.pkl")

tabnet = TabNetClassifier()
tabnet.load_model("models/tabnet_heart.zip")

FEATURES = [
    "age","sex","cp","trestbps","chol","fbs","restecg",
    "thalach","exang","oldpeak","slope","ca","thal"
]

# ------------------ Routes ------------------
@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(request: Request):
    form = await request.form()

    input_data = {feature: float(form[feature]) for feature in FEATURES}

    df = pd.DataFrame([input_data])
    scaled = scaler.transform(df)

    prob = tabnet.predict_proba(scaled)[0][1]
    prediction = "YES" if prob >= 0.5 else "NO"

    return {
        "prediction": prediction,
        "probability": round(float(prob), 3)
    }
