
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests
import os

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Drift Monitoring",
    layout="wide"
)

# Dashboard title
st.title("Credit Card Fraud - Drift Monitoring Dashboard")

st.write(
    "Monitor dataset drift and fraud detection model performance."
)

# Load model performance data
comparison = pd.read_csv(
    "notebook/models/model_performance_comparison.csv",
    index_col=0
)

# Load drift monitoring summary
summary = pd.read_csv(
    "notebook/models/drift_monitoring_summary.csv"
)

# Load automated drift alerts through FastAPI
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

try:
    response = requests.get(
        f"{API_URL}/alerts",
        timeout=10
    )
    response.raise_for_status()

    drift_alert = pd.DataFrame(response.json())

except requests.RequestException as error:
    st.error(f"Unable to fetch drift alerts from API: {error}")
    st.stop()

# Load drift alert history
alert_history = pd.read_csv(
    "notebook/models/drift_alert_history.csv"
)

# Convert timestamps and show newest records first
alert_history["Detected At"] = pd.to_datetime(
    alert_history["Detected At"],
    errors="coerce"
)

alert_history = (
    alert_history
    .sort_values("Detected At", ascending=False)
    .reset_index(drop=True)
)

# Fetch monitoring summary from FastAPI
try:
    summary_response = requests.get(
        f"{API_URL}/summary",
        timeout=10
    )
    summary_response.raise_for_status()
    api_summary = summary_response.json()

except requests.RequestException as error:
    st.error(f"Unable to fetch monitoring summary: {error}")
    st.stop()

# Display key metrics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Baseline ROC-AUC",
    round(comparison.loc["ROC_AUC", "Baseline"], 4)
)

col2.metric(
    "Drifted ROC-AUC",
    round(comparison.loc["ROC_AUC", "Drifted"], 4)
)

drifted_recall = summary.loc[
    summary["Metric"] == "Drifted Fraud Recall",
    "Value"
].iloc[0]

col3.metric(
    "Drifted Fraud Recall",
    f"{drifted_recall:.2%}"
)

# Live Drift Monitoring Summary
st.subheader("Live Drift Monitoring Summary")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Features Checked",
    api_summary.get("total_features", 0)
)

metric2.metric(
    "Critical Alerts",
    api_summary.get("critical_alerts", 0)
)

metric3.metric(
    "Warnings",
    api_summary.get("warning_alerts", 0)
)

metric4.metric(
    "Stable Features",
    api_summary.get("stable_features", 0)
)

# Display latest monitoring timestamp
if "Detected At" in drift_alert.columns:
    latest_timestamp = pd.to_datetime(
        drift_alert["Detected At"],
        errors="coerce"
    ).max()

    if pd.notna(latest_timestamp):
        st.info(
            f"Last Monitoring Run: {latest_timestamp.strftime('%d-%m-%Y %H:%M:%S')}"
        )

# Performance comparison
st.subheader("Model Performance Comparison")

# Automated Data Drift Alert
st.subheader("Automated Data Drift Alert")

for _, row in drift_alert.iterrows():

    if row["Alert Status"] == "Critical":
        st.error(
            f"CRITICAL DRIFT DETECTED in {row['Feature']} feature"
        )

    elif row["Alert Status"] == "Warning":
        st.warning(
            f"WARNING: Drift detected in {row['Feature']} feature"
        )

    else:
        st.success(
            f"STABLE: No significant drift in {row['Feature']} feature"
        )

st.dataframe(drift_alert)

st.dataframe(comparison)

# Performance chart
st.subheader("Performance Visualization")

# Drift Alert History
st.subheader("Drift Alert History")

st.dataframe(
    alert_history,
    use_container_width=True
)

# Latest Monitoring Results
st.subheader("Latest Monitoring Results")

latest_total = len(drift_alert)

latest_critical = (
    drift_alert["Alert Status"] == "Critical"
).sum()

latest_warning = (
    drift_alert["Alert Status"] == "Warning"
).sum()

latest_stable = (
    drift_alert["Alert Status"] == "Stable"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Latest Features Checked", latest_total)
col2.metric("Critical Alerts", latest_critical)
col3.metric("Warnings", latest_warning)
col4.metric("Stable Features", latest_stable)

st.dataframe(
    drift_alert,
    use_container_width=True
)

# Drift Alert Analytics
st.subheader("Drift Alert Analytics")

total_alerts = len(alert_history)

critical_count = (
    alert_history["Alert Status"] == "Critical"
).sum()

warning_count = (
    alert_history["Alert Status"] == "Warning"
).sum()

stable_count = (
    alert_history["Alert Status"] == "Stable"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Alerts", total_alerts)
col2.metric("Critical", critical_count)
col3.metric("Warning", warning_count)
col4.metric("Stable", stable_count)

# Alert Status Distribution
st.subheader("Alert Status Distribution")

alert_counts = (
    alert_history["Alert Status"]
    .value_counts()
    .reindex(
        ["Critical", "Warning", "Stable"],
        fill_value=0
    )
)

st.bar_chart(alert_counts)

# Feature-Level Drift Analytics
st.subheader("Feature-Level Drift Analytics")

feature_counts = alert_history["Feature"].value_counts()

if not feature_counts.empty:
    most_affected_feature = feature_counts.idxmax()
    st.metric(
        "Most Frequently Drifted Feature",
        most_affected_feature
    )

    st.bar_chart(feature_counts)
else:
    st.info("No drift history available yet.")

fig, ax = plt.subplots(figsize=(10, 5))

comparison.plot(kind="bar", ax=ax)

ax.set_ylabel("Performance Score")
ax.set_title("Baseline vs Drifted Model")
plt.xticks(rotation=0)

st.pyplot(fig)

# Drift monitoring summary
st.subheader("Drift Monitoring Summary")

st.dataframe(summary)

st.success("Fraud drift monitoring dashboard loaded successfully!")
