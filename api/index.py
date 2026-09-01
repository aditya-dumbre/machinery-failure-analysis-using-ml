from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(
    title="Machinery Failure Analysis API",
    description="Serverless Machine Failure Prediction API and Dashboard",
    version="1.0.0",
)


def find_file(relative_path: str) -> Optional[Path]:
    base_dirs = [
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent,
        Path.cwd(),
    ]
    for b in base_dirs:
        candidate = b / relative_path
        if candidate.exists():
            return candidate
    return None


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['temperature_difference'] = df['Process temperature [K]'] - df['Air temperature [K]']
    df['Mechanical Power [W]'] = np.round(
        (df['Torque [Nm]'] * df['Rotational speed [rpm]'] * 2 * np.pi) / 60, 4
    )
    return df


def type_encode(value: str) -> int:
    mapping = {'L': 0, 'M': 1, 'H': 2}
    return mapping.get(str(value).strip().upper(), 0)


model_bundle: Optional[Dict[str, Any]] = None
model = None
scaler = None
feature_names = None
model_metrics: Dict[str, Any] = {}

model_file = find_file("model.pkl")
if model_file and model_file.exists():
    try:
        model_bundle = joblib.load(model_file)
        model = model_bundle.get('model')
        scaler = model_bundle.get('scaler')
        feature_names = model_bundle.get('feature_names')
        model_metrics = model_bundle.get('metrics', {})
    except Exception as e:
        print(f"Error loading model.pkl: {e}")


class PredictionInput(BaseModel):
    type: str
    air_temp: float
    process_temp: float
    rpm: float
    torque: float
    tool_wear: float


@app.get("/", response_class=HTMLResponse)
def home():
    template_file = find_file("templates/index.html")
    if template_file and template_file.exists():
        return HTMLResponse(content=template_file.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="""
        <!DOCTYPE html>
        <html>
        <head><title>Machinery Failure Analysis API</title></head>
        <body style="font-family: sans-serif; padding: 2rem; background: #0a0c0f; color: #c8d6e5;">
            <h2>Machinery Failure Analysis API</h2>
            <p>Model status: <strong>Online</strong></p>
            <p>Visit <a href="/docs" style="color: #00e5ff;">/docs</a> for interactive API documentation.</p>
        </body>
        </html>
        """
    )


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model_not_ready",
        "model_ready": model is not None,
    }


@app.get("/status")
def status():
    return {
        "trained": model is not None,
        "metrics": model_metrics,
    }


@app.post("/train")
def train():
    if model is not None:
        return {"success": True, "metrics": model_metrics}
    return {
        "error": "Pre-trained model not found on server. Please ensure model.pkl is deployed."
    }


@app.post("/predict")
def predict(data: PredictionInput):
    if model is None or scaler is None or feature_names is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready yet. Ensure model.pkl is generated and deployed.",
        )

    row = {
        'Type': type_encode(data.type),
        'Air temperature [K]': float(data.air_temp),
        'Process temperature [K]': float(data.process_temp),
        'Rotational speed [rpm]': float(data.rpm),
        'Torque [Nm]': float(data.torque),
        'Tool wear [min]': float(data.tool_wear),
    }

    df_row = pd.DataFrame([row])
    engineered_df = engineer_features(df_row)[feature_names]
    scaled_array = scaler.transform(engineered_df)
    scaled_features = pd.DataFrame(scaled_array, columns=feature_names)

    prediction = int(model.predict(scaled_features)[0])
    probabilities = model.predict_proba(scaled_features)[0]

    prob_fail = round(float(probabilities[1]) * 100, 2)
    prob_ok = round(float(probabilities[0]) * 100, 2)

    return {
        'prediction': prediction,
        'probability_failure': prob_fail,
        'probability_ok': prob_ok,
        'label': 'FAILURE PREDICTED' if prediction == 1 else 'MACHINE OK',
    }
