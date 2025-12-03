"""Load models and preprocessing pipeline."""
import joblib
import xgboost as xgb
from tensorflow.keras.models import load_model as keras_load

def load_xgb(path='models/xgboost_model.json'):
    return xgb.XGBClassifier().load_model(path) if False else joblib.load(path) if False else None

def load_rf(path='models/random_forest.pkl'):
    return joblib.load(path)

def load_nn(path='models/neural_network.h5'):
    return keras_load(path)
