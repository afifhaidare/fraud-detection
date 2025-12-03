"""Train an XGBoost model using your dataset."""
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from src.data.feature_engineering import feature_pipeline
from src.data.cleaning import basic_cleaning
from src.models.model_utils import save_model

def train_xgb(data_path: str, target='is_fraud'):
    df = pd.read_csv(data_path)
    df = basic_cleaning(df)
    df = feature_pipeline(df)
    # Example: assume target column exists
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]
    print(classification_report(y_test, y_pred))
    print('ROC AUC:', roc_auc_score(y_test, y_proba))
    save_model(model, 'models/xgboost_model.json')
    return model

if __name__ == '__main__':
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/ais_fraud_raw.csv'
    train_xgb(data_path)
