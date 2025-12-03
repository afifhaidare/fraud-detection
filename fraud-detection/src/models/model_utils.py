"""Helpers for model training and evaluation."""
import joblib
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def save_model(model, path: str):
    joblib.dump(model, path)

def load_model(path: str):
    return joblib.load(path)

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else None
    print(classification_report(y_test, y_pred))
    if y_proba is not None:
        print('ROC AUC:', roc_auc_score(y_test, y_proba))
    print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))
