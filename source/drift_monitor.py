
import os
import pandas as pd
import joblib
from scipy.stats import ks_2samp
from datetime import datetime

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")

INCOMING_DATA_PATH = os.path.join(
    BASE_DIR, "incoming_data", "simulated_transactions.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "notebook", "models", "fraud_detection_baseline.pkl"
)

ALERT_PATH = os.path.join(
    BASE_DIR, "notebook", "models", "drift_alert.csv"
)

HISTORY_PATH = os.path.join(
    BASE_DIR, "notebook", "models", "drift_alert_history.csv"
)

print("Drift monitoring script initialized.")



# Load reference and incoming transaction datasets
reference_df = pd.read_csv(DATA_PATH)
incoming_df = pd.read_csv(INCOMING_DATA_PATH)

# Separate input features from target
X_reference = reference_df.drop("Class", axis=1)
X_incoming = incoming_df.drop("Class", axis=1)

# Recreate the original training split for reference data
from sklearn.model_selection import train_test_split

y = reference_df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X_reference,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Check incoming dataset columns
missing_features = set(X_train.columns) - set(X_incoming.columns)

if missing_features:
    raise ValueError(
        f"Incoming data is missing features: {missing_features}"
    )

# Keep feature columns in the same order
X_incoming = X_incoming[X_train.columns]

# Load trained model
model = joblib.load(MODEL_PATH)

print("Reference data:", X_train.shape)
print("Incoming data:", X_incoming.shape)
print("Trained model loaded successfully.")



# Run drift detection for all features
drift_results = []

for feature in X_train.columns:

    ks_statistic, p_value = ks_2samp(
    X_train[feature],
    X_incoming[feature]
)

    # Classify drift severity
    if p_value < 0.01:
        alert_status = "Critical"
    elif p_value < 0.05:
        alert_status = "Warning"
    else:
        alert_status = "Stable"

    drift_results.append({
        "Feature": feature,
        "KS Statistic": ks_statistic,
        "P-Value": p_value,
        "Alert Status": alert_status,
        "Detected At": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    })

# Create results DataFrame
drift_alert = pd.DataFrame(drift_results)

print("\nDrift Detection Results:")
print(drift_alert)

# Save latest drift results
drift_alert.to_csv(
    ALERT_PATH,
    index=False
)

# Append results to alert history
if os.path.exists(HISTORY_PATH):
    old_history = pd.read_csv(HISTORY_PATH)

    updated_history = pd.concat(
        [old_history, drift_alert],
        ignore_index=True
    )
else:
    updated_history = drift_alert.copy()

updated_history.to_csv(
    HISTORY_PATH,
    index=False
)

print("\nDrift results saved successfully.")
print("Total historical records:", len(updated_history))