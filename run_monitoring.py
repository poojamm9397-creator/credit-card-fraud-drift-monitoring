
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def run_script(script_name):
    script_path = BASE_DIR / script_name

    print(f"\nRunning {script_name}...")

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=BASE_DIR,
        check=True
    )

    print(f"{script_name} completed successfully.")

if __name__ == "__main__":
    print("Starting Credit Card Fraud Drift Monitoring...")

    run_script("source/create_simulated_data.py")
    run_script("source/drift_monitor.py")

    print("\nMonitoring workflow completed successfully!")
    print("Latest drift alerts and history have been updated.")
