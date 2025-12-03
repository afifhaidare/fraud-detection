"""FastAPI prediction service (simple)."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import json, time
import pandas as pd
from src.models.model_utils import load_model, save_model
from src.data.feature_engineering import feature_pipeline
from src.data.cleaning import basic_cleaning

app = FastAPI(title='Fraud Analytics API')

class Transaction(BaseModel):
    # define flexible model - allow any keys
    __root__: dict

LOG_FILE = 'logs/predictions_log.json'

def log_prediction(entry: dict):
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')
    except Exception as e:
        print('Logging failed', e)

@app.post('/predict')
def predict(transaction: Transaction):
    data = transaction.__root__
    df = pd.DataFrame([data])
    df = basic_cleaning(df)
    df = feature_pipeline(df)
    # Load model - for demonstration, user should replace with actual model loading
    raise HTTPException(status_code=501, detail='Model serving not implemented in this stub. Replace with your trained model loading logic.')
    # Example log (unreachable)
    # log_prediction({ 'timestamp': time.time(), 'input': data, 'prediction': 0.5, 'model': 'xgboost' })
    # return {{ 'fraud_probability': 0.5 }}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
