
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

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

col3.metric(
    "Fraud Recall",
    "90%"
)

# Performance comparison
st.subheader("Model Performance Comparison")

st.dataframe(comparison)

# Performance chart
st.subheader("Performance Visualization")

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
