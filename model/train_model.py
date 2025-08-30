"""
Train models and save scaler + models to disk.
Run: python model/train_model.py
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

os.makedirs('model/models', exist_ok=True)

df = pd.read_csv('data/sample_students.csv')

FEATURES = [
    'cgpa', 'tenth_percent', 'twelfth_percent',
    'num_projects', 'internships', 'coding_score',
    'extra_curricular', 'algorithms_course', 'university_rank'
]

X = df[FEATURES]
y = df['placed']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# Evaluate
for name, model, Xs in [
    ('LogisticRegression', lr, X_test_scaled),
    ('RandomForest', rf, X_test)
]:
    preds = model.predict(Xs)
    probs = model.predict_proba(Xs)[:, 1]
    print('---', name)
    print(classification_report(y_test, preds, digits=4))
    print('ROC AUC:', roc_auc_score(y_test, probs))

# Save models
joblib.dump(scaler, 'model/models/scaler.pkl')
joblib.dump(lr, 'model/models/lr_model.pkl')
joblib.dump(rf, 'model/models/rf_model.pkl')
print('Saved scaler + models to model/models/')
