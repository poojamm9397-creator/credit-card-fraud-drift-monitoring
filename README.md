# Credit Card Fraud Detection – Automated Data Drift Monitoring

## 1. Project Overview

This project implements an automated data drift monitoring system for a credit card fraud detection model.

It monitors changes in incoming transaction data, identifies feature-level drift, generates alerts, maintains historical monitoring records, and provides an interactive dashboard to visualize monitoring results.

The project also evaluates model performance before and after simulated data drift.

## 2. Project Objectives

- Explore and preprocess credit card transaction data.
- Train and evaluate a baseline fraud detection model.
- Generate simulated incoming transaction data.
- Detect feature-level data drift using the Kolmogorov-Smirnov (KS) test.
- Classify drift results as Stable, Warning, or Critical.
- Maintain current drift alerts and historical records.
- Expose monitoring results through FastAPI.
- Visualize drift alerts and model performance through Streamlit.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Streamlit
- FastAPI
- Uvicorn
- Requests
- Jupyter Notebook

## 4. Project Structure

```text
credit-card-fraud-drift-monitoring/
│
├── notebook/
│   ├── 01_data_exploration.ipynb
│   ├── data_drift_report.html
│   ├── data_drift_report_simulated.html
│   └── models/
│       ├── baseline_metrics.csv
│       ├── drift_alert.csv
│       ├── drift_alert_history.csv
│       ├── drift_monitoring_summary.csv
│       ├── fraud_detection_baseline.pkl
│       ├── model_performance_comparison.csv
│       └── model_performance_comparison.png
│
├── source/
│   ├── api.py
│   ├── create_simulated_data.py
│   ├── dashboard.py
│   └── drift_monitor.py
│
├── run_monitoring.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Model Evaluation Metrics

The project uses the following metrics:

- **ROC-AUC:** Measures the model's ability to distinguish between fraudulent and legitimate transactions.
- **PR-AUC:** Evaluates precision and recall performance, particularly useful for imbalanced datasets.
- **Fraud Precision:** Measures how many transactions predicted as fraudulent are actually fraudulent.
- **Fraud Recall:** Measures how many actual fraudulent transactions are successfully detected.

## 6. Automated Drift Monitoring

The monitoring workflow:

1. Generates simulated incoming transaction data.
2. Compares incoming transaction features against reference data.
3. Applies the KS statistical test to detect distribution changes.
4. Calculates feature-level drift statistics and p-values.
5. Classifies each feature into Stable, Warning, or Critical status.
6. Saves the latest drift results in `drift_alert.csv`.
7. Appends monitoring records to `drift_alert_history.csv`.

## 7. FastAPI Integration

FastAPI exposes the monitoring results through three endpoints.

| Endpoint | Description |
|---|---|
| `GET /` | Checks API availability |
| `GET /alerts` | Retrieves the latest feature-level drift alerts |
| `GET /summary` | Retrieves the monitoring summary |

## 8. Streamlit Dashboard

The interactive dashboard displays:

- Baseline and drifted model performance.
- Fraud recall.
- Total features checked.
- Critical drift alerts.
- Warning alerts.
- Stable features.
- Automated feature-level drift notifications.
- Drift alert history.
- Alert status distribution.
- Feature-level drift analytics.
- Model performance comparison charts.

## 9. Installation and Execution

Run all commands from the project root directory with the Python virtual environment activated.

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the monitoring workflow

```bash
python run_monitoring.py
```

This generates simulated transaction data and updates the latest drift alerts and monitoring history.

### Step 3: Start the FastAPI server

Open a separate terminal and execute:

```bash
uvicorn source.api:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### Step 4: Launch the Streamlit dashboard

Open another terminal and execute:

```bash
streamlit run source/dashboard.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

**Important:** Keep the FastAPI and Streamlit terminals running while using the dashboard. Run the monitoring workflow again whenever you want to generate a new monitoring result.

## 10. Key Findings

The simulated model evaluation produced the following results:

| Metric | Baseline | Drifted |
|---|---:|---:|
| ROC-AUC | 0.9721 | 0.9562 |
| Fraud Recall | 92% | 90% |

The monitoring experiment also identified a Critical drift alert for the Amount feature, while the other 29 monitored features were classified as Stable in the displayed run.

These results demonstrate how changes in transaction data distributions can be identified and how model performance can be evaluated under simulated drift conditions.

## 11. Conclusion

This project demonstrates an end-to-end machine learning monitoring workflow combining automated data drift detection, statistical testing, alert generation, historical tracking, REST API integration, and interactive visualization.

It provides a foundation for monitoring machine learning models and identifying potential changes in incoming transaction data.

**Note:** This is a simulated monitoring project and is not yet a production deployment connected to a live banking transaction stream.