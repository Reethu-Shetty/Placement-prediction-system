# Placement Prediction System

## Overview
A simple project that generates synthetic student placement data, trains two models (Logistic Regression and Random Forest), and exposes a Flask web app to predict placement probability for a student profile.

## Steps to run locally

1. Create a virtual environment and activate it:
   - python -m venv venv
   - source venv/bin/activate   # (Linux / macOS)
   - venv\Scripts\activate      # (Windows)

2. Install dependencies:
   pip install -r requirements.txt

3. Generate synthetic dataset:
   python data/generate_dataset.py

4. Train models:
   python model/train_model.py

5. Run the Flask app:
   python app/app.py

6. Open http://127.0.0.1:5000 in your browser.

## Notes
- The dataset is synthetic (file: data/sample_students.csv). For production or research use, replace with real data and re-train.
- You can improve the project by:
  - adding EDA notebooks,
  - model explainability (SHAP),
  - hyperparameter tuning,
  - saving validation metrics and plots,
  - adding user authentication and a DB to store results.
