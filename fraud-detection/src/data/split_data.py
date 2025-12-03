"""Train-test split utilities"""
import pandas as pd
from sklearn.model_selection import train_test_split

def split(df: pd.DataFrame, target='is_fraud', test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
