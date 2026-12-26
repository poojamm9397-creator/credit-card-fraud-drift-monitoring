# Credit Card Fraud Detection – Data Drift Monitoring

## Project Overview
This project monitors data drift and evaluates the impact of changing data distributions on a credit card fraud detection model.

It includes baseline model training, simulated data drift, model performance comparison, and an interactive Streamlit dashboard.

## Objectives
- Explore and preprocess credit card transaction data.
- Build a baseline fraud detection model.
- Simulate data drift.
- Evaluate model performance before and after drift.
- Monitor performance using key evaluation metrics.
- Visualize results through an interactive dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Streamlit
- Jupyter Notebook

## Project Structure
- `data/` – Dataset
- `models/` – Trained model and monitoring metrics
- `notebook/` – Data exploration and model development
- `source/` – Streamlit dashboard
- `requirements.txt` – Project dependencies

## Model Evaluation Metrics
- ROC-AUC
- PR-AUC
- Fraud Precision
- Fraud Recall

## Dashboard
The Streamlit dashboard displays:
- Baseline model performance
- Drifted model performance
- Performance comparison charts
- Drift monitoring summary

## How to Run

Run all commands from the project root folder with your virtual environment activated.

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the complete monitoring workflow:

   ```bash
   python run_monitoring.py
   ```

3. Start the FastAPI server in a separate terminal:

```bash
uvicorn source.api:app --reload
```

The API will be available at:

- API documentation: http://127.0.0.1:8000/docs
- Get drift alerts: http://127.0.0.1:8000/alerts
- Get monitoring summary: http://127.0.0.1:8000/summary

4. Launch the Streamlit dashboard in another terminal:

```bash
streamlit run source/dashboard.py
```

5. Open the local URL displayed in the terminal.

### Monitoring Workflow

- Generates simulated incoming transactions.
- Detects feature-level data drift using the KS test.
- Classifies drift as Stable, Warning, or Critical.
- Saves current alerts and historical monitoring results.
- Exposes current drift alerts and monitoring summaries through FastAPI.
- Displays monitoring analytics through Streamlit.

## Key Findings
The baseline model achieved a ROC-AUC of approximately 0.9721 and fraud recall of 92%.

After simulated data drift, ROC-AUC decreased to approximately 0.9562 and fraud recall to 90%.

These results demonstrate how changes in data distribution can affect fraud detection performance.

## Conclusion
This project demonstrates a practical approach to monitoring machine learning model performance under simulated data drift using Python and Streamlit.