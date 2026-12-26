from fastapi import FastAPI
import pandas as pd
import os

app = FastAPI(
    title="Credit Card Fraud Drift Monitoring API",
    description="API for accessing fraud drift monitoring results",
    version="1.0"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALERT_PATH = os.path.join(
    BASE_DIR, "notebook", "models", "drift_alert.csv"
)

@app.get("/")
def home():
    return {
        "message": "Credit Card Fraud Drift Monitoring API is running"
    }

@app.get("/alerts")
def get_alerts():
    if not os.path.exists(ALERT_PATH):
        return {"message": "No drift alert report found"}

    alerts = pd.read_csv(ALERT_PATH)
    return alerts.to_dict(orient="records")

@app.get("/summary")
def get_summary():
    if not os.path.exists(ALERT_PATH):
        return {"message": "No drift alert report found"}

    alerts = pd.read_csv(ALERT_PATH)

    return {
        "total_features": len(alerts),
        "critical_alerts": int((alerts["Alert Status"] == "Critical").sum()),
        "warning_alerts": int((alerts["Alert Status"] == "Warning").sum()),
        "stable_features": int((alerts["Alert Status"] == "Stable").sum())
    }