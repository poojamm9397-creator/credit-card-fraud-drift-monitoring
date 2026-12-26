
import subprocess
import sys

def run_script(script_name):
    print(f"\nRunning {script_name}...")
    result = subprocess.run(
        [sys.executable, script_name],
        check=True
    )
    print(f"{script_name} completed successfully.")

if __name__ == "__main__":
    print("Starting Credit Card Fraud Drift Monitoring...")

    run_script("source/create_simulated_data.py")
    run_script("source/drift_monitor.py")

    print("\nMonitoring workflow completed successfully!")
    print("Latest drift alerts and history have been updated.")
