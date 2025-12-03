"""Train a Random Forest model (stub)."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src.data.cleaning import basic_cleaning
from src.data.feature_engineering import feature_pipeline
from src.models.model_utils import save_model, evaluate_model

def train_rf(data_path: str, target='is_fraud'):
    df = pd.read_csv(data_path)
    df = basic_cleaning(df)
    df = feature_pipeline(df)
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=100, n_jobs=-1)
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model, 'models/random_forest.pkl')
    return model
