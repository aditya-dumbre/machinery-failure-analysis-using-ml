# 🛠️ Machinery Failure Analysis Using ML

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/Framework-Scikit--Learn%20%7C%20XGBoost-orange)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Predictive maintenance and failure analysis system powered by Machine Learning. This project aims to analyze industrial machinery sensor data to predict equipment failures before they occur, optimizing uptime and reducing maintenance costs.

---

## 📌 Features

* **Failure Classification:** Predicts whether a machine will fail and classifies the specific type of failure (e.g., Tool Wear, Heat Dissipation, Overstrain).
* **Exploratory Data Analysis (EDA):** Interactive notebooks detailing feature correlations, distributions, and anomaly patterns.
* **Feature Engineering:** Advanced signal processing, rolling window statistics, and sensor degradation metrics.
* **Model Comparison:** Evaluates multiple algorithms including Random Forests, XGBoost, and LightGBM.

---

## 📊 Dataset Overview

<details>
<summary><b>🔍 Click to expand Dataset Details</b></summary>

The model typically leverages synthetic or real-world industrial telemetry data containing:
* **UID / Product ID:** Unique identifiers and quality variants (Low, Medium, High).
* **Air Temperature [K]:** Ambient operational temperature.
* **Process Temperature [K]:** Internal machinery process temperature.
* **Rotational Speed [rpm]:** Calculated speed from applied torque.
* **Torque [Nm]:** Torque values centered around a normal distribution.
* **Tool Wear [min]:** The duration of tool usage contributing to wear and tear.
</details>

---

## ⚙️ Installation & Setup

Follow these steps to get the project running locally on your machine.

### 1. Clone the Repository
```bash
git clone [https://github.com/aditya-dumbre/machinery-failure-analysis-using-ml.git](https://github.com/aditya-dumbre/machinery-failure-analysis-using-ml.git)
cd machinery-failure-analysis-using-ml

# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
