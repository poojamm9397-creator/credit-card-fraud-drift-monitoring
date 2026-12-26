
import os
import pandas as pd

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Input and output paths
INPUT_PATH = os.path.join(
    BASE_DIR, "incoming_data", "new_transactions.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "incoming_data", "simulated_transactions.csv"
)

# Load incoming transactions
df = pd.read_csv(INPUT_PATH)

# Simulate a change in transaction Amount
df["Amount"] = df["Amount"] * 3 + 50

# Save simulated incoming transactions
df.to_csv(OUTPUT_PATH, index=False)

print("Simulated transaction data created successfully!")
print("Dataset shape:", df.shape)
print("Original average Amount:", pd.read_csv(INPUT_PATH)["Amount"].mean())
print("Simulated average Amount:", df["Amount"].mean())
print("Saved to:", OUTPUT_PATH)
