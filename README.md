# 🛠️ Machinery Failure Analysis Using ML

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/Framework-Scikit--Learn-orange)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Deployment: Vercel](https://img.shields.io/badge/Deployment-Vercel-black.svg)](https://vercel.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Predictive maintenance and machine failure analysis system powered by Machine Learning. This project analyzes industrial machinery sensor telemetry to predict equipment failures before they occur, optimizing uptime and reducing maintenance costs.

---

## 📌 Features

* **Failure Classification:** Predicts whether a machine will fail with high accuracy (~99% accuracy & 0.999 ROC-AUC).
* **Interactive Web Dashboard:** Cyberpunk/Industrial telemetry dashboard with real-time prediction bars and gauges.
* **Serverless REST API:** High-performance FastAPI endpoints ready for Vercel serverless deployment.
* **Feature Engineering:** Computes temperature differential ($\Delta T$) and mechanical power ($P = \tau \cdot \omega$) from raw sensor telemetry.
* **Imbalance Handling:** Utilizes SMOTE (Synthetic Minority Over-sampling Technique) to balance machine failure class distributions during training.

---

## 📊 Telemetry Features

The predictive model leverages industrial telemetry parameters:
* **Machine Type:** Quality variant — Low (`L`), Medium (`M`), High (`H`).
* **Air Temperature [K]:** Ambient operational temperature.
* **Process Temperature [K]:** Internal machinery process temperature.
* **Rotational Speed [rpm]:** Operating spindle speed.
* **Torque [Nm]:** Torque applied to the machinery.
* **Tool Wear [min]:** Tool usage duration in minutes.

---

## ⚙️ Installation & Local Setup

### 1. Clone & Setup Virtual Environment
```bash
git clone https://github.com/aditya-dumbre/machinery-failure-analysis-using-ml.git
cd machinery-failure-analysis-using-ml

# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model (Optional / Pre-trained bundle included)
```bash
python train_model.py
```

### 4. Run the Local Server
```bash
uvicorn api.index:app --reload --port 8000
```
Open [http://localhost:8000](http://localhost:8000) in your browser to view the interactive dashboard.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web telemetry dashboard |
| `GET` | `/health` | Healthcheck and model readiness status |
| `GET` | `/status` | Model training status and evaluation metrics |
| `POST` | `/predict` | Predicts machine failure status and failure probability |
| `POST` | `/train` | Returns model training metrics |

### Sample Prediction Request
```json
POST /predict
{
  "type": "L",
  "air_temp": 300.0,
  "process_temp": 310.0,
  "rpm": 1500.0,
  "torque": 40.0,
  "tool_wear": 10.0
}
```

### Sample Prediction Response
```json
{
  "prediction": 0,
  "probability_failure": 0.0,
  "probability_ok": 100.0,
  "label": "MACHINE OK"
}
```

---

## 🚀 Deployment to Vercel

1. **Push Changes to GitHub:**
   ```bash
   git add .
   git commit -m "Configure Vercel serverless deployment"
   git push origin main
   ```

2. **Import into Vercel:**
   - Go to [vercel.com](https://vercel.com) and click **"Add New Project"**.
   - Import `machinery-failure-analysis-using-ml`.
   - Keep default settings and click **"Deploy"**.
